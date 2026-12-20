#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("ULTRALYTICS_NO_INSTALL", "1")

import time
import rospy
import cv2
import numpy as np
import torch

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion

from ultralytics import YOLO

# SAM original
from segment_anything import sam_model_registry, SamPredictor


class CutieAdapter:
    """
    這裡先做成 adapter。
    你先把 YOLO11 + Depth + SAM 測通之後，
    再把 Cutie 官方 repo 的 inference API 接進 initialize() / track()。
    """

    def __init__(self, config_path, weights_path, enabled=True):
        self.enabled = enabled
        self.initialized = False

        if not self.enabled:
            rospy.logwarn("[Cutie] Disabled. Using SAM masks only.")
            return

        rospy.logwarn("[Cutie] Adapter is placeholder. Connect your Cutie inference API here.")
        rospy.logwarn("[Cutie] For now, output will use SAM masks at re-init frames only.")

    def initialize(self, frame_bgr, masks_by_id):
        """
        frame_bgr: H,W,3 uint8
        masks_by_id: dict[int] -> H,W bool
        """
        if not self.enabled:
            return masks_by_id

        # TODO:
        # 1. convert frame to RGB tensor
        # 2. convert masks_by_id into multi-object label mask
        # 3. feed to Cutie memory initialization
        self.initialized = True
        return masks_by_id

    def track(self, frame_bgr):
        """
        return masks_by_id: dict[int] -> H,W bool
        """
        if not self.enabled or not self.initialized:
            return None

        # TODO:
        # 1. feed current frame to Cutie
        # 2. return current multi-object masks
        return None


class Yolo11SamCutieNode:
    def __init__(self):
        rospy.init_node("yolo11_sam_cutie_node", anonymous=False)
        self.bridge = CvBridge()
        gp = lambda k, d: rospy.get_param("~" + k, d)

        self.image_topic = gp("image_topic", "/camera/color/image_raw")
        self.depth_topic = gp("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.info_topic = gp("info_topic", "/camera/color/camera_info")
        self.camera_tf = gp("camera_tf", "camera_color_optical_frame")

        self.yolo_model_path = gp("yolo_model", "")
        self.yolo_conf = float(gp("yolo_conf", 0.30))
        self.yolo_imgsz = int(gp("yolo_imgsz", 640))
        self.cls_stem = int(gp("cls_stem", 0))

        self.sam_checkpoint = gp("sam_checkpoint", "")
        self.sam_model_type = gp("sam_model_type", "vit_h")

        self.enable_cutie = bool(gp("enable_cutie", True))
        self.cutie_config = gp("cutie_config", "")
        self.cutie_weights = gp("cutie_weights", "")

        self.top_k = int(gp("top_k", 3))
        self.roi_pad_ratio = float(gp("roi_pad_ratio", 0.15))
        self.depth_roi_ratio = float(gp("depth_roi_ratio", 0.50))
        self.depth_min_pixels = int(gp("depth_min_pixels", 20))
        self.depth_z_min = float(gp("depth_z_min", 0.05))
        self.depth_z_max = float(gp("depth_z_max", 4.00))

        self.reinit_interval = int(gp("reinit_interval", 30))

        self.color = None
        self.depth_m = None
        self.K = None
        self.frame_id = 0
        self.prev_time = time.time()

        rospy.loginfo(f"[YOLO11] Loading model: {self.yolo_model_path}")
        self.yolo = YOLO(self.yolo_model_path)

        rospy.loginfo(f"[SAM] Loading checkpoint: {self.sam_checkpoint}")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[self.sam_model_type](checkpoint=self.sam_checkpoint)
        sam.to(device=device)
        self.sam_predictor = SamPredictor(sam)
        rospy.loginfo(f"[SAM] Ready on {device}")

        self.cutie = CutieAdapter(
            config_path=self.cutie_config,
            weights_path=self.cutie_weights,
            enabled=self.enable_cutie
        )

        self.pose_pub = rospy.Publisher("/stem_roi_poses", PoseArray, queue_size=1)

        rospy.Subscriber(self.info_topic, CameraInfo, self._info_cb, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, self._depth_cb, queue_size=1)
        rospy.Subscriber(
            self.image_topic,
            Image,
            self._image_cb,
            queue_size=1,
            buff_size=2**24
        )

        rospy.loginfo("[Yolo11SamCutie] Ready.")

    def _info_cb(self, msg):
        if self.K is None:
            self.K = np.array([
                [msg.K[0], 0, msg.K[2]],
                [0, msg.K[4], msg.K[5]],
                [0, 0, 1]
            ], dtype=np.float64)

    def _depth_cb(self, msg):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, "passthrough").astype(np.float32)
            self.depth_m = d * 0.001 if d.max() > 10 else d
        except Exception as e:
            rospy.logwarn_throttle(1.0, f"[Depth] convert failed: {e}")

    def _image_cb(self, msg):
        try:
            self.color = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self._process()
        except Exception as e:
            rospy.logwarn_throttle(1.0, f"[Image] process failed: {e}")

    def _clip_box(self, box, W, H):
        x1, y1, x2, y2 = box
        x1 = int(np.clip(x1, 0, W - 1))
        y1 = int(np.clip(y1, 0, H - 1))
        x2 = int(np.clip(x2, 0, W - 1))
        y2 = int(np.clip(y2, 0, H - 1))
        return [x1, y1, x2, y2]

    def _pad_box(self, box, W, H, pad_ratio):
        x1, y1, x2, y2 = map(float, box)
        bw = x2 - x1
        bh = y2 - y1
        px = bw * pad_ratio
        py = bh * pad_ratio
        return self._clip_box([x1 - px, y1 - py, x2 + px, y2 + py], W, H)

    def _bbox_depth_median(self, box):
        if self.depth_m is None:
            return None

        H, W = self.depth_m.shape[:2]
        x1, y1, x2, y2 = self._clip_box(box, W, H)

        if x2 <= x1 or y2 <= y1:
            return None

        r = self.depth_roi_ratio
        bw = x2 - x1
        bh = y2 - y1

        cx1 = int(x1 + (1.0 - r) * 0.5 * bw)
        cx2 = int(x2 - (1.0 - r) * 0.5 * bw)
        cy1 = int(y1 + (1.0 - r) * 0.5 * bh)
        cy2 = int(y2 - (1.0 - r) * 0.5 * bh)

        roi = self.depth_m[cy1:cy2, cx1:cx2]
        vals = roi[
            (roi > self.depth_z_min) &
            (roi < self.depth_z_max) &
            np.isfinite(roi)
        ]

        if vals.size < self.depth_min_pixels:
            return None

        return float(np.median(vals))

    def _detect_topk_by_depth(self, img_bgr):
        H, W = img_bgr.shape[:2]

        results = self.yolo.predict(
            source=img_bgr,
            imgsz=self.yolo_imgsz,
            conf=self.yolo_conf,
            verbose=False,
            classes=[self.cls_stem]
        )[0]

        candidates = []

        if results.boxes is None:
            return candidates, results

        for i, box_tensor in enumerate(results.boxes.xyxy):
            box = box_tensor.cpu().numpy().astype(float)
            z = self._bbox_depth_median(box)

            if z is None:
                continue

            padded_box = self._pad_box(box, W, H, self.roi_pad_ratio)

            candidates.append({
                "raw_box": self._clip_box(box, W, H),
                "roi_box": padded_box,
                "z": z
            })

        candidates.sort(key=lambda c: c["z"])
        return candidates[:self.top_k], results

    def _sam_segment_boxes(self, img_bgr, candidates):
        """
        用 SAM 對 top-k ROI 做 box prompt。
        回傳 masks_by_id: dict[int] -> H,W bool
        """
        if not candidates:
            return {}

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        self.sam_predictor.set_image(img_rgb)

        masks_by_id = {}

        for obj_id, cand in enumerate(candidates, start=1):
            box = np.array(cand["roi_box"], dtype=np.float32)

            masks, scores, logits = self.sam_predictor.predict(
                point_coords=None,
                point_labels=None,
                box=box,
                multimask_output=True
            )

            if masks is None or len(masks) == 0:
                continue

            best_idx = int(np.argmax(scores))
            mask = masks[best_idx].astype(bool)

            # 可選：只保留 ROI 內部，避免 SAM 擴太遠
            H, W = mask.shape[:2]
            x1, y1, x2, y2 = cand["roi_box"]
            roi_limit = np.zeros((H, W), dtype=bool)
            roi_limit[y1:y2 + 1, x1:x2 + 1] = True
            mask = mask & roi_limit

            masks_by_id[obj_id] = mask

        return masks_by_id

    def _mask_to_3d_pose(self, mask):
        if self.K is None or self.depth_m is None:
            return None

        v, u = np.where(mask)
        if len(u) < self.depth_min_pixels:
            return None

        z = self.depth_m[v, u]
        valid = (
            (z > self.depth_z_min) &
            (z < self.depth_z_max) &
            np.isfinite(z)
        )

        if valid.sum() < self.depth_min_pixels:
            return None

        u = u[valid]
        v = v[valid]
        z = z[valid]

        # 取 mask 中較靠近相機的區域，避免背景混入
        z_med = float(np.median(z))
        near = np.abs(z - z_med) < 0.08

        if near.sum() >= self.depth_min_pixels:
            u = u[near]
            v = v[near]
            z = z[near]

        # 葉莖根部：取 mask 中畫面最下方的一批點
        idx = np.argsort(v)[::-1][:30]
        fu = int(np.median(u[idx]))
        fv = int(np.median(v[idx]))
        fz = float(np.median(z[idx]))

        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]

        x = (fu - cx) * fz / fx
        y = (fv - cy) * fz / fy

        return x, y, fz, fu, fv

    def _publish_poses(self, masks_by_id):
        pa = PoseArray()
        pa.header.stamp = rospy.Time.now()
        pa.header.frame_id = self.camera_tf

        for obj_id, mask in masks_by_id.items():
            p = self._mask_to_3d_pose(mask)
            if p is None:
                continue

            x, y, z, u, v = p
            pose = Pose()
            pose.position = Point(x, y, z)
            pose.orientation = Quaternion(0, 0, 0, 1)
            pa.poses.append(pose)

        self.pose_pub.publish(pa)

    def _draw_vis(self, img_bgr, candidates, masks_by_id, results, fps):
        vis = img_bgr.copy()
        H, W = vis.shape[:2]

        # 所有 YOLO bbox：灰色
        if results is not None and results.boxes is not None:
            for box_tensor in results.boxes.xyxy:
                x1, y1, x2, y2 = self._clip_box(
                    box_tensor.cpu().numpy().astype(float),
                    W,
                    H
                )
                cv2.rectangle(vis, (x1, y1), (x2, y2), (100, 100, 100), 1)

        # top-k ROI：白框
        for idx, cand in enumerate(candidates, start=1):
            x1, y1, x2, y2 = cand["roi_box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)
            cv2.putText(
                vis,
                f"ROI {idx} Z={cand['z']:.3f}m",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2
            )

        # masks
        colors = {
            1: np.array([0, 255, 255], dtype=np.uint8),
            2: np.array([255, 0, 255], dtype=np.uint8),
            3: np.array([0, 255, 0], dtype=np.uint8),
        }

        overlay = vis.copy()

        for obj_id, mask in masks_by_id.items():
            color = colors.get(obj_id, np.array([255, 255, 0], dtype=np.uint8))
            overlay[mask] = np.clip(
                overlay[mask] * 0.35 + color * 0.65,
                0,
                255
            ).astype(np.uint8)

            p = self._mask_to_3d_pose(mask)
            if p is not None:
                x, y, z, u, v = p
                cv2.circle(overlay, (u, v), 8, (0, 0, 255), -1)
                cv2.circle(overlay, (u, v), 8, (255, 255, 255), 2)
                cv2.putText(
                    overlay,
                    f"ID{obj_id} {z:.3f}m",
                    (u + 10, v - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

        vis = overlay

        cv2.putText(
            vis,
            f"FPS:{fps:.1f}  YOLO11+Depth+SAM+Cutie test",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 220, 0),
            2
        )

        cv2.imshow("YOLO11 + Depth ROI + SAM + Cutie", vis)
        cv2.waitKey(1)

    def _process(self):
        if self.color is None or self.depth_m is None or self.K is None:
            return

        self.frame_id += 1

        img = self.color.copy()
        now = time.time()
        dt = max(now - self.prev_time, 1e-3)
        self.prev_time = now
        fps = 1.0 / dt

        need_reinit = (
            self.frame_id == 1 or
            self.frame_id % self.reinit_interval == 0 or
            not self.cutie.initialized
        )

        candidates = []
        results = None
        masks_by_id = None

        if need_reinit:
            candidates, results = self._detect_topk_by_depth(img)

            if len(candidates) == 0:
                rospy.logwarn_throttle(1.0, "[Pipeline] No valid depth YOLO candidates.")
                self._draw_vis(img, [], {}, results, fps)
                return

            masks_by_id = self._sam_segment_boxes(img, candidates)

            if len(masks_by_id) == 0:
                rospy.logwarn_throttle(1.0, "[SAM] No masks generated.")
                self._draw_vis(img, candidates, {}, results, fps)
                return

            self.cutie.initialize(img, masks_by_id)

        else:
            masks_by_id = self.cutie.track(img)

            # 目前 adapter 還沒接真正 Cutie，所以 fallback：定期才有 SAM mask
            if masks_by_id is None:
                candidates, results = self._detect_topk_by_depth(img)
                masks_by_id = self._sam_segment_boxes(img, candidates)

        self._publish_poses(masks_by_id)
        self._draw_vis(img, candidates, masks_by_id, results, fps)


if __name__ == "__main__":
    node = Yolo11SamCutieNode()
    rospy.spin()