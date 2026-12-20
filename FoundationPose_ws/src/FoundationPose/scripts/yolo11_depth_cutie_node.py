#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("ULTRALYTICS_NO_INSTALL", "1")

import sys
import time
import traceback

import rospy
import cv2
import numpy as np

from cv_bridge import CvBridge
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseArray, Pose, Point, Quaternion

from ultralytics import YOLO


class CutieAdapter:
    """
    接上 /home/haha/Cutie 的 adapter。

    initialize(frame_bgr, masks_by_id):
        把 YOLO/SAM 產生的 masks_by_id 轉成 Cutie label mask，
        丟給 processor.step(image, mask, objects=objects)。

    track(frame_bgr):
        Cutie 初始化完成後，只丟 image，讓 Cutie 用 memory 追蹤。
    """

    def __init__(self, enabled=True, python_path="", config_path="", weights_path=""):
        self.enabled = enabled
        self.python_path = python_path
        self.config_path = config_path
        self.weights_path = weights_path

        self.ready = False
        self.initialized = False

        self.model = None
        self.processor = None
        self.objects = []
        self.last_masks_by_id = {}

        self.device = "cuda"

        if not self.enabled:
            rospy.logwarn("[Cutie] Disabled.")
            return

        if self.python_path and self.python_path not in sys.path:
            sys.path.insert(0, self.python_path)
            rospy.loginfo(f"[Cutie] Added python path: {self.python_path}")

        self._load_cutie()

    def _load_cutie(self):
        try:
            import torch
            from cutie.inference.inference_core import InferenceCore
            from cutie.utils.get_default_model import get_default_model

            if not torch.cuda.is_available():
                rospy.logwarn("[Cutie] CUDA is not available. Cutie usually expects CUDA.")
                self.device = "cpu"
            else:
                self.device = "cuda"

            if self.weights_path:
                if not os.path.exists(self.weights_path):
                    rospy.logwarn(f"[Cutie] cutie_weights not found: {self.weights_path}")
                else:
                    rospy.loginfo(f"[Cutie] weights file exists: {self.weights_path}")

            rospy.loginfo("[Cutie] Loading default Cutie model...")

            old_cwd = os.getcwd()
            try:
                if self.python_path and os.path.isdir(self.python_path):
                    os.chdir(self.python_path)

                self.model = get_default_model()

            finally:
                os.chdir(old_cwd)

            self.model.eval()

            if self.device == "cuda":
                self.model = self.model.cuda()

            self.processor = InferenceCore(self.model, cfg=self.model.cfg)
            self.processor.max_internal_size = 480

            self.ready = True
            rospy.loginfo("[Cutie] Ready. Real Cutie tracking is enabled.")

        except Exception as e:
            rospy.logwarn(f"[Cutie] Failed to load Cutie: {e}")
            rospy.logwarn(traceback.format_exc())
            rospy.logwarn("[Cutie] Cutie not ready. Keep YOLO display alive.")
            self.ready = False

    def _frame_to_tensor(self, frame_bgr):
        """
        BGR numpy image -> RGB torch tensor, shape 3xHxW, float.
        Cutie demo 使用 torchvision.transforms.functional.to_tensor(PIL image)。
        """
        from torchvision.transforms.functional import to_tensor
        from PIL import Image

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        image_tensor = to_tensor(pil_img).float()

        if self.device == "cuda":
            image_tensor = image_tensor.cuda()

        return image_tensor

    def _masks_by_id_to_label_mask(self, masks_by_id, H, W):
        """
        dict[int -> bool mask] 轉成 Cutie 要的 label mask：
        background = 0
        object 1 = 1
        object 2 = 2
        object 3 = 3
        """
        label = np.zeros((H, W), dtype=np.uint8)
        valid_objects = []

        for obj_id in sorted(masks_by_id.keys()):
            mask = masks_by_id[obj_id]

            if mask is None:
                continue

            mask = mask.astype(bool)

            if int(mask.sum()) == 0:
                continue

            label[mask] = int(obj_id)
            valid_objects.append(int(obj_id))

        return label, valid_objects

    def _label_mask_to_masks_by_id(self, label_mask):
        """
        Cutie output label mask -> dict[int -> bool mask]
        """
        masks_by_id = {}

        ids = np.unique(label_mask)
        ids = ids[ids != 0]

        for obj_id in ids:
            masks_by_id[int(obj_id)] = label_mask == obj_id

        return masks_by_id

    def initialize(self, frame_bgr, masks_by_id):
        """
        初始化或更新 Cutie memory。
        """
        self.last_masks_by_id = masks_by_id

        if not self.enabled or not self.ready:
            self.initialized = False
            return masks_by_id

        try:
            import torch

            H, W = frame_bgr.shape[:2]
            label_np, objects = self._masks_by_id_to_label_mask(masks_by_id, H, W)

            if len(objects) == 0:
                rospy.logwarn("[Cutie] initialize skipped: no valid objects.")
                self.initialized = False
                return masks_by_id

            image_tensor = self._frame_to_tensor(frame_bgr)
            mask_tensor = torch.from_numpy(label_np.astype(np.uint8))

            if self.device == "cuda":
                mask_tensor = mask_tensor.cuda()

            self.objects = objects

            with torch.inference_mode():
                if self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        output_prob = self.processor.step(
                            image_tensor,
                            mask_tensor,
                            objects=self.objects
                        )
                else:
                    output_prob = self.processor.step(
                        image_tensor,
                        mask_tensor,
                        objects=self.objects
                    )

                out_mask = self.processor.output_prob_to_mask(output_prob)

            out_np = out_mask.detach().cpu().numpy().astype(np.uint8)
            out_masks_by_id = self._label_mask_to_masks_by_id(out_np)

            if len(out_masks_by_id) == 0:
                rospy.logwarn("[Cutie] initialize produced empty output.")
                self.initialized = False
                return masks_by_id

            self.last_masks_by_id = out_masks_by_id
            self.initialized = True

            rospy.loginfo_throttle(1.0, f"[Cutie] Initialized with objects: {self.objects}")

            return out_masks_by_id

        except Exception as e:
            rospy.logwarn(f"[Cutie] initialize failed: {e}")
            rospy.logwarn(traceback.format_exc())
            self.initialized = False
            return masks_by_id

    def track(self, frame_bgr):
        """
        Cutie tracking。
        """
        if not self.enabled or not self.ready or not self.initialized:
            return None

        try:
            import torch

            image_tensor = self._frame_to_tensor(frame_bgr)

            with torch.inference_mode():
                if self.device == "cuda":
                    with torch.cuda.amp.autocast():
                        output_prob = self.processor.step(image_tensor)
                else:
                    output_prob = self.processor.step(image_tensor)

                out_mask = self.processor.output_prob_to_mask(output_prob)

            out_np = out_mask.detach().cpu().numpy().astype(np.uint8)
            masks_by_id = self._label_mask_to_masks_by_id(out_np)

            if len(masks_by_id) == 0:
                rospy.logwarn_throttle(2.0, "[Cutie] track produced empty mask.")
                return self.last_masks_by_id

            self.last_masks_by_id = masks_by_id
            return masks_by_id

        except Exception as e:
            rospy.logwarn(f"[Cutie] track failed: {e}")
            rospy.logwarn(traceback.format_exc())
            return None


class Yolo11DepthCutieNode:
    def __init__(self):
        rospy.init_node("yolo11_depth_cutie_node", anonymous=False)

        self.bridge = CvBridge()
        gp = lambda k, d: rospy.get_param("~" + k, d)

        # Topics
        self.image_topic = gp("image_topic", "/camera/color/image_raw")
        self.depth_topic = gp("depth_topic", "/camera/aligned_depth_to_color/image_raw")
        self.info_topic = gp("info_topic", "/camera/color/camera_info")
        self.camera_tf = gp("camera_tf", "camera_color_optical_frame")

        # YOLO segmentation model
        self.yolo_model_path = gp("yolo_model", "")
        self.yolo_conf = float(gp("yolo_conf", 0.30))
        self.yolo_imgsz = int(gp("yolo_imgsz", 640))
        self.cls_stem = int(gp("cls_stem", 1))

        # Cutie
        self.enable_cutie = bool(gp("enable_cutie", True))
        self.cutie_python_path = gp("cutie_python_path", "")
        self.cutie_config = gp("cutie_config", "")
        self.cutie_weights = gp("cutie_weights", "")

        # ROI / depth
        self.top_k = int(gp("top_k", 3))
        self.roi_pad_ratio = float(gp("roi_pad_ratio", 0.05))
        self.depth_roi_ratio = float(gp("depth_roi_ratio", 0.50))
        self.depth_min_pixels = int(gp("depth_min_pixels", 20))
        self.depth_z_min = float(gp("depth_z_min", 0.05))
        self.depth_z_max = float(gp("depth_z_max", 4.00))
        self.depth_mask_tol = float(gp("depth_mask_tol", 0.08))

        # Cutie 初始化設定
        self.yolo_init_frames = int(gp("yolo_init_frames", 5))
        self.reinit_interval = int(gp("reinit_interval", -1))

        # State
        self.color = None
        self.depth_m = None
        self.K = None
        self.frame_count = 0
        self.yolo_init_success_count = 0
        self.prev_time = time.time()

        # Debug dump：儲存 YOLO ROI / mask / depth-filtered mask
        script_dir = os.path.dirname(os.path.abspath(__file__))
        self.debug_dump_dir = os.path.join(script_dir, "yolo_roi_mask_debug")
        os.makedirs(self.debug_dump_dir, exist_ok=True)

        # 避免每幀狂存，預設只存前 200 次有候選的畫面
        self.save_debug_images = bool(gp("save_debug_images", True))
        self.max_debug_save_frames = int(gp("max_debug_save_frames", 200))
        self.debug_save_count = 0

        rospy.loginfo(f"[DebugDump] Saving YOLO ROI/mask images to: {self.debug_dump_dir}")

        # Load YOLO
        if not self.yolo_model_path:
            rospy.logerr("[YOLO] yolo_model is empty.")
            raise RuntimeError("yolo_model is empty")

        rospy.loginfo(f"[YOLO] Loading model: {self.yolo_model_path}")
        self.yolo = YOLO(self.yolo_model_path)

        # Cutie adapter
        self.cutie = CutieAdapter(
            enabled=self.enable_cutie,
            python_path=self.cutie_python_path,
            config_path=self.cutie_config,
            weights_path=self.cutie_weights
        )

        # Publisher
        self.pose_pub = rospy.Publisher("/stem_roi_poses", PoseArray, queue_size=1)
        self.debug_img_pub = rospy.Publisher("/yolo11_depth_cutie/debug_image", Image, queue_size=1)

        # Subscribers
        rospy.Subscriber(self.info_topic, CameraInfo, self._info_cb, queue_size=1)
        rospy.Subscriber(self.depth_topic, Image, self._depth_cb, queue_size=1)
        rospy.Subscriber(
            self.image_topic,
            Image,
            self._image_cb,
            queue_size=1,
            buff_size=2 ** 24
        )

        rospy.loginfo("[Yolo11DepthCutie] Ready.")
        rospy.loginfo(f"[Yolo11DepthCutie] image_topic = {self.image_topic}")
        rospy.loginfo(f"[Yolo11DepthCutie] depth_topic = {self.depth_topic}")
        rospy.loginfo(f"[Yolo11DepthCutie] info_topic  = {self.info_topic}")
        rospy.loginfo(f"[Yolo11DepthCutie] YOLO init success target = {self.yolo_init_frames}")

    def _info_cb(self, msg):
        if self.K is None:
            self.K = np.array([
                [msg.K[0], 0.0, msg.K[2]],
                [0.0, msg.K[4], msg.K[5]],
                [0.0, 0.0, 1.0]
            ], dtype=np.float64)
            rospy.loginfo("[CameraInfo] Intrinsic K received.")

    def _depth_cb(self, msg):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, "passthrough").astype(np.float32)

            if np.nanmax(d) > 10.0:
                d = d * 0.001

            self.depth_m = d

        except Exception as e:
            rospy.logwarn_throttle(1.0, f"[Depth] convert failed: {e}")

    def _image_cb(self, msg):
        try:
            self.color = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self._process()
        except Exception as e:
            rospy.logwarn_throttle(1.0, f"[Image] process failed: {e}")
            rospy.logwarn_throttle(3.0, traceback.format_exc())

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

        return self._clip_box(
            [x1 - px, y1 - py, x2 + px, y2 + py],
            W,
            H
        )

    def _bbox_depth_median(self, box):
        """
        在 bbox 中央區域取 depth median。
        """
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

        if cx2 <= cx1 or cy2 <= cy1:
            return None

        roi = self.depth_m[cy1:cy2, cx1:cx2]

        vals = roi[
            (roi > self.depth_z_min) &
            (roi < self.depth_z_max) &
            np.isfinite(roi)
        ]

        if vals.size < self.depth_min_pixels:
            return None

        return float(np.median(vals))

    def _get_yolo_mask(self, result, i, W, H):
        """
        從 Ultralytics segmentation result 取出第 i 個 mask。
        """
        if result.masks is None:
            return None

        try:
            if hasattr(result.masks, "data") and result.masks.data is not None:
                m = result.masks.data[i].cpu().numpy()

                if m.shape[0] != H or m.shape[1] != W:
                    m = cv2.resize(m, (W, H), interpolation=cv2.INTER_NEAREST)

                return m > 0.5

        except Exception as e:
            rospy.logwarn_throttle(2.0, f"[YOLO mask] masks.data failed: {e}")

        try:
            if hasattr(result.masks, "xy") and result.masks.xy is not None:
                poly = result.masks.xy[i]
                m = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(m, [np.int32(poly)], 1)
                return m.astype(bool)

        except Exception as e:
            rospy.logwarn_throttle(2.0, f"[YOLO mask] masks.xy failed: {e}")

        return None

    def _detect_topk_by_depth(self, img_bgr):
        """
        YOLO segmentation 偵測葉莖。

        改良版：
        - 不只看深度最近
        - 先確認 YOLO mask 與 depth-filtered mask 有足夠面積
        - 避免選到最近但遮罩最爛的候選
        - 最後從有效候選中選最多 top_k 個
        """
        H, W = img_bgr.shape[:2]

        classes_arg = None if self.cls_stem < 0 else [self.cls_stem]

        result = self.yolo.predict(
            source=img_bgr,
            imgsz=self.yolo_imgsz,
            conf=self.yolo_conf,
            verbose=False,
            classes=classes_arg
        )[0]

        candidates = []

        if result.boxes is None or len(result.boxes) == 0:
            return candidates, result

        if self.depth_m is None:
            return candidates, result

        depth_valid = (
            (self.depth_m > self.depth_z_min) &
            (self.depth_m < self.depth_z_max) &
            np.isfinite(self.depth_m)
        )

        for i, box_tensor in enumerate(result.boxes.xyxy):
            raw_box = box_tensor.cpu().numpy().astype(float)
            z = self._bbox_depth_median(raw_box)

            if z is None:
                continue

            raw_box_clipped = self._clip_box(raw_box, W, H)
            roi_box = self._pad_box(raw_box_clipped, W, H, self.roi_pad_ratio)

            x1, y1, x2, y2 = roi_box
            if x2 <= x1 or y2 <= y1:
                continue

            conf = None
            cls_id = None

            try:
                conf = float(result.boxes.conf[i].cpu().numpy())
            except Exception:
                conf = 0.0

            try:
                cls_id = int(result.boxes.cls[i].cpu().numpy())
            except Exception:
                cls_id = -1

            yolo_mask = self._get_yolo_mask(result, i, W, H)

            if yolo_mask is None:
                rospy.logwarn_throttle(
                    2.0,
                    "[YOLO mask] No segmentation mask. Skip this candidate."
                )
                continue

            roi_limit = np.zeros((H, W), dtype=bool)
            roi_limit[y1:y2 + 1, x1:x2 + 1] = True

            depth_near = np.abs(self.depth_m - z) < self.depth_mask_tol

            yolo_roi_mask = yolo_mask.astype(bool) & roi_limit
            depth_filtered_mask = yolo_roi_mask & depth_valid & depth_near

            yolo_pixels = int(yolo_roi_mask.sum())
            depth_pixels = int(depth_filtered_mask.sum())

            # bbox 面積，用來過濾不合理的小 mask 或過大的雜訊
            roi_area = max(1, int((x2 - x1 + 1) * (y2 - y1 + 1)))
            yolo_ratio = yolo_pixels / float(roi_area)
            depth_ratio = depth_pixels / float(roi_area)

            # 太小代表 mask 很可能不可靠，直接不要
            if yolo_pixels < self.depth_min_pixels:
                rospy.logwarn_throttle(
                    2.0,
                    f"[Candidate] Skip: YOLO mask too small. pixels={yolo_pixels}"
                )
                continue

            if depth_pixels < self.depth_min_pixels:
                rospy.logwarn_throttle(
                    2.0,
                    f"[Candidate] Skip: depth-filtered mask too small. pixels={depth_pixels}"
                )
                continue

            # 避免整個 ROI 都被吃滿，通常代表 YOLO mask 很粗或切到背景
            if yolo_ratio > 0.85:
                rospy.logwarn_throttle(
                    2.0,
                    f"[Candidate] Skip: YOLO mask too large in ROI. ratio={yolo_ratio:.2f}"
                )
                continue

            # 分數：近的優先，但也考慮 mask 有效面積與 conf
            # z 越小越好，所以後面 sort 還是以 z 為主
            quality_score = (
                depth_pixels * 1.0 +
                yolo_pixels * 0.2 +
                float(conf) * 100.0
            )

            candidates.append({
                "raw_box": raw_box_clipped,
                "roi_box": roi_box,
                "z": z,
                "conf": conf,
                "cls_id": cls_id,
                "yolo_mask": yolo_mask,
                "yolo_pixels": yolo_pixels,
                "depth_pixels": depth_pixels,
                "yolo_ratio": yolo_ratio,
                "depth_ratio": depth_ratio,
                "quality_score": quality_score,
            })

        # 先過濾品質，再從有效候選中選最近的 top_k
        # 排序優先順序：
        # 1. 深度近
        # 2. depth-filtered mask 面積大
        # 3. confidence 高
        candidates.sort(
            key=lambda c: (
                c["z"],
                -c["depth_pixels"],
                -c["conf"]
            )
        )

        return candidates[:self.top_k], result

    def _boxes_to_depth_masks(self, candidates, H, W):
        """
        產生葉莖 mask。

        這版改成：
        - 主要相信 YOLO mask + bbox
        - depth 只排除明顯背景，不用太嚴格切掉葉莖
        - 如果 mask 被切成多段，選擇「最靠近 bbox 底部」的 component
        """

        masks_by_id = {}

        if self.depth_m is None:
            return masks_by_id

        depth_valid = (
            (self.depth_m > self.depth_z_min) &
            (self.depth_m < self.depth_z_max) &
            np.isfinite(self.depth_m)
        )

        for obj_id, cand in enumerate(candidates, start=1):
            # 用 raw_box，不用 padded ROI，避免吃到旁邊葉片
            x1, y1, x2, y2 = cand["raw_box"]
            z0 = cand["z"]

            if x2 <= x1 or y2 <= y1:
                continue

            bbox_limit = np.zeros((H, W), dtype=bool)
            bbox_limit[y1:y2 + 1, x1:x2 + 1] = True

            yolo_mask = cand.get("yolo_mask", None)

            if yolo_mask is not None:
                base_mask = yolo_mask.astype(bool) & bbox_limit
            else:
                base_mask = bbox_limit

            # depth 只做寬鬆過濾，不要太嚴格
            # 原本 depth_mask_tol=0.08 太容易把細長葉莖切斷
            loose_tol = max(self.depth_mask_tol * 2.5, 0.18)
            depth_near_loose = np.abs(self.depth_m - z0) < loose_tol

            mask = base_mask & depth_valid & depth_near_loose

            raw_mask = mask.copy()

            mask_u8 = (mask.astype(np.uint8) * 255)

            kernel_open = np.ones((3, 3), np.uint8)
            kernel_close = np.ones((5, 5), np.uint8)

            mask_u8 = cv2.morphologyEx(
                mask_u8,
                cv2.MORPH_OPEN,
                kernel_open,
                iterations=1
            )

            mask_u8 = cv2.morphologyEx(
                mask_u8,
                cv2.MORPH_CLOSE,
                kernel_close,
                iterations=1
            )

            # 重點：不要選最大塊，改選最靠近 bbox 底部的葉莖塊
            mask_u8 = self._keep_component_near_bbox_bottom(mask_u8, cand["raw_box"])

            final_mask = mask_u8 > 0

            if int(final_mask.sum()) < self.depth_min_pixels:
                rospy.logwarn_throttle(
                    2.0,
                    f"[Mask] ID{obj_id} final mask too small, skip this object."
                )

                self._save_yolo_debug_images(
                    self.color if self.color is not None else np.zeros((H, W, 3), dtype=np.uint8),
                    cand,
                    obj_id,
                    final_mask=None,
                    raw_mask=raw_mask
                )
                continue

            masks_by_id[obj_id] = final_mask

            self._save_yolo_debug_images(
                self.color if self.color is not None else np.zeros((H, W, 3), dtype=np.uint8),
                cand,
                obj_id,
                final_mask=final_mask,
                raw_mask=raw_mask
            )

        return masks_by_id

    def _safe_crop(self, img, box):
        x1, y1, x2, y2 = map(int, box)

        if img.ndim == 2:
            H, W = img.shape[:2]
        else:
            H, W = img.shape[:2]

        x1 = int(np.clip(x1, 0, W - 1))
        x2 = int(np.clip(x2, 0, W - 1))
        y1 = int(np.clip(y1, 0, H - 1))
        y2 = int(np.clip(y2, 0, H - 1))

        if x2 <= x1 or y2 <= y1:
            return None

        return img[y1:y2 + 1, x1:x2 + 1].copy()


    def _save_yolo_debug_images(self, img_bgr, cand, obj_id, final_mask=None, raw_mask=None):
        """
        儲存每個 YOLO 候選目標的：
        1. 原圖 ROI crop
        2. YOLO mask crop
        3. depth-filtered final mask crop
        4. ROI overlay crop
        5. full-frame overlay
        """
        if not self.save_debug_images:
            return

        if self.debug_save_count >= self.max_debug_save_frames:
            return

        try:
            frame_id = self.frame_count
            x1, y1, x2, y2 = cand["roi_box"]
            z = cand.get("z", -1.0)
            conf = cand.get("conf", None)

            prefix = f"frame_{frame_id:06d}_obj_{obj_id:02d}_z_{z:.3f}"
            if conf is not None:
                prefix += f"_conf_{conf:.2f}"

            roi_crop = self._safe_crop(img_bgr, [x1, y1, x2, y2])
            if roi_crop is not None:
                cv2.imwrite(os.path.join(self.debug_dump_dir, prefix + "_01_roi_bgr.png"), roi_crop)

            # YOLO 原始 mask
            yolo_mask = cand.get("yolo_mask", None)
            if yolo_mask is not None:
                yolo_u8 = (yolo_mask.astype(np.uint8) * 255)
                yolo_crop = self._safe_crop(yolo_u8, [x1, y1, x2, y2])
                if yolo_crop is not None:
                    cv2.imwrite(os.path.join(self.debug_dump_dir, prefix + "_02_yolo_mask.png"), yolo_crop)

            # depth-filtered 前的 raw mask，若有傳入就存
            if raw_mask is not None:
                raw_u8 = (raw_mask.astype(np.uint8) * 255)
                raw_crop = self._safe_crop(raw_u8, [x1, y1, x2, y2])
                if raw_crop is not None:
                    cv2.imwrite(os.path.join(self.debug_dump_dir, prefix + "_03_raw_depth_mask.png"), raw_crop)

            # final mask：真正給 Cutie 的 mask
            if final_mask is not None:
                final_u8 = (final_mask.astype(np.uint8) * 255)
                final_crop = self._safe_crop(final_u8, [x1, y1, x2, y2])
                if final_crop is not None:
                    cv2.imwrite(os.path.join(self.debug_dump_dir, prefix + "_04_final_mask_to_cutie.png"), final_crop)

            # ROI overlay crop
            if final_mask is not None:
                overlay = img_bgr.copy()
                overlay[final_mask] = np.clip(
                    overlay[final_mask] * 0.35 + np.array([0, 255, 255]) * 0.65,
                    0,
                    255
                ).astype(np.uint8)

                cv2.rectangle(overlay, (x1, y1), (x2, y2), (255, 255, 255), 2)
                cv2.putText(
                    overlay,
                    f"ID{obj_id} Z={z:.3f}",
                    (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 255, 255),
                    2
                )

                overlay_crop = self._safe_crop(overlay, [x1, y1, x2, y2])
                if overlay_crop is not None:
                    cv2.imwrite(os.path.join(self.debug_dump_dir, prefix + "_05_overlay_roi.png"), overlay_crop)

                cv2.imwrite(os.path.join(self.debug_dump_dir, prefix + "_06_overlay_full.png"), overlay)

            self.debug_save_count += 1

        except Exception as e:
            rospy.logwarn_throttle(2.0, f"[DebugDump] save failed: {e}")

    def _keep_largest_component(self, mask_u8):
        if mask_u8 is None or cv2.countNonZero(mask_u8) == 0:
            return mask_u8

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8,
            connectivity=8
        )

        if num_labels <= 1:
            return mask_u8

        largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
        out = np.zeros_like(mask_u8)
        out[labels == largest] = 255
        return out


    def _keep_component_near_bbox_bottom(self, mask_u8, bbox):
        """
        從多個 component 裡，選比較像葉莖根部的那一塊。

        不選最大塊。
        不選 bbox 中心。
        選擇：
        - 底部 y 值越大越好
        - 垂直高度越高越好
        - 面積不能太小
        """

        if mask_u8 is None or cv2.countNonZero(mask_u8) == 0:
            return mask_u8

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8,
            connectivity=8
        )

        if num_labels <= 1:
            return mask_u8

        x1, y1, x2, y2 = map(float, bbox)
        bbox_h = max(1.0, y2 - y1)
        bbox_w = max(1.0, x2 - x1)

        best_label = None
        best_score = -1e18

        for label_id in range(1, num_labels):
            area = float(stats[label_id, cv2.CC_STAT_AREA])

            if area < self.depth_min_pixels:
                continue

            cx = stats[label_id, cv2.CC_STAT_LEFT]
            cy = stats[label_id, cv2.CC_STAT_TOP]
            cw = stats[label_id, cv2.CC_STAT_WIDTH]
            ch = stats[label_id, cv2.CC_STAT_HEIGHT]

            bottom_y = cy + ch

            # 正規化
            bottom_score = (bottom_y - y1) / bbox_h
            height_score = ch / bbox_h
            width_score = cw / bbox_w
            area_score = area / max(1.0, bbox_w * bbox_h)

            # 葉莖通常是細長、往下延伸，所以：
            # 1. 越靠 bbox 下方越好
            # 2. 垂直高度越長越好
            # 3. 太寬的 component 可能是葉片/背景，稍微扣分
            score = (
                bottom_score * 5.0 +
                height_score * 3.0 +
                area_score * 1.0 -
                width_score * 1.0
            )

            if score > best_score:
                best_score = score
                best_label = label_id

        if best_label is None:
            return np.zeros_like(mask_u8)

        out = np.zeros_like(mask_u8)
        out[labels == best_label] = 255
        return out

    def _keep_component_best_overlap_bbox(self, mask_u8, bbox):
        """
        從 mask_u8 的多個連通區中，選擇與 YOLO raw bbox 最吻合的那一塊。

        不用 bbox 中心，避免葉莖偏左/偏右/偏下時選錯。

        評分邏輯：
        - component 有多少比例落在 bbox 內
        - component 在 bbox 內的像素數
        - component 不要大面積跑到 bbox 外
        """
        if mask_u8 is None or cv2.countNonZero(mask_u8) == 0:
            return mask_u8

        H, W = mask_u8.shape[:2]

        x1, y1, x2, y2 = map(int, bbox)
        x1 = int(np.clip(x1, 0, W - 1))
        x2 = int(np.clip(x2, 0, W - 1))
        y1 = int(np.clip(y1, 0, H - 1))
        y2 = int(np.clip(y2, 0, H - 1))

        if x2 <= x1 or y2 <= y1:
            return mask_u8

        bbox_mask = np.zeros((H, W), dtype=bool)
        bbox_mask[y1:y2 + 1, x1:x2 + 1] = True

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask_u8,
            connectivity=8
        )

        if num_labels <= 1:
            return mask_u8

        best_label = None
        best_score = -1e18

        for label_id in range(1, num_labels):
            comp = labels == label_id
            area = int(stats[label_id, cv2.CC_STAT_AREA])

            if area < self.depth_min_pixels:
                continue

            inside = int(np.logical_and(comp, bbox_mask).sum())
            outside = area - inside

            if inside < self.depth_min_pixels:
                continue

            inside_ratio = inside / float(max(area, 1))

            # 分數：
            # 1. 優先 component 大部分在 bbox 裡
            # 2. 再看 bbox 內有效像素數
            # 3. 懲罰跑出 bbox 外太多
            score = inside_ratio * 1000.0 + inside - outside * 0.5

            if score > best_score:
                best_score = score
                best_label = label_id

        if best_label is None:
            return np.zeros_like(mask_u8)

        out = np.zeros_like(mask_u8)
        out[labels == best_label] = 255
        return out


    def _mask_to_root_pose(self, mask):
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

        z_med = float(np.median(z))
        near = np.abs(z - z_med) < self.depth_mask_tol

        if near.sum() >= self.depth_min_pixels:
            u = u[near]
            v = v[near]
            z = z[near]

        k = min(30, len(v))
        idx = np.argsort(v)[::-1][:k]

        fu = int(np.median(u[idx]))
        fv = int(np.median(v[idx]))
        fz = float(np.median(z[idx]))

        fx = self.K[0, 0]
        fy = self.K[1, 1]
        cx = self.K[0, 2]
        cy = self.K[1, 2]

        x = (fu - cx) * fz / fx
        y = (fv - cy) * fz / fy

        return {
            "x": x,
            "y": y,
            "z": fz,
            "u": fu,
            "v": fv
        }

    def _publish_poses(self, masks_by_id):
        pa = PoseArray()
        pa.header.stamp = rospy.Time.now()
        pa.header.frame_id = self.camera_tf

        for obj_id in sorted(masks_by_id.keys()):
            pose_info = self._mask_to_root_pose(masks_by_id[obj_id])
            if pose_info is None:
                continue

            pose = Pose()
            pose.position = Point(
                pose_info["x"],
                pose_info["y"],
                pose_info["z"]
            )
            pose.orientation = Quaternion(0, 0, 0, 1)
            pa.poses.append(pose)

        self.pose_pub.publish(pa)

    def _draw_vis(self, img_bgr, result, candidates, masks_by_id, fps, mode_text):
        vis = img_bgr.copy()
        H, W = vis.shape[:2]

        if result is not None and result.boxes is not None:
            for box_tensor in result.boxes.xyxy:
                x1, y1, x2, y2 = self._clip_box(
                    box_tensor.cpu().numpy().astype(float),
                    W,
                    H
                )
                cv2.rectangle(vis, (x1, y1), (x2, y2), (100, 100, 100), 1)

        for idx, cand in enumerate(candidates, start=1):
            x1, y1, x2, y2 = cand["roi_box"]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (255, 255, 255), 2)

            label = f"ROI{idx} Z={cand['z']:.3f}m"
            if cand.get("conf") is not None:
                label += f" C={cand['conf']:.2f}"
            if cand.get("depth_pixels") is not None:
                label += f" Dpx={cand['depth_pixels']}"
            cv2.putText(
                vis,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.50,
                (255, 255, 255),
                2
            )

        overlay = vis.copy()

        color_map = {
            1: np.array([0, 255, 255], dtype=np.uint8),
            2: np.array([255, 0, 255], dtype=np.uint8),
            3: np.array([0, 255, 0], dtype=np.uint8),
            4: np.array([255, 255, 0], dtype=np.uint8),
            5: np.array([0, 128, 255], dtype=np.uint8),
        }

        for obj_id in sorted(masks_by_id.keys()):
            mask = masks_by_id[obj_id]

            if mask is None or mask.sum() == 0:
                continue

            color = color_map.get(obj_id, np.array([255, 255, 255], dtype=np.uint8))

            overlay[mask] = np.clip(
                overlay[mask] * 0.35 + color * 0.65,
                0,
                255
            ).astype(np.uint8)

            pose_info = self._mask_to_root_pose(mask)
            if pose_info is not None:
                u = pose_info["u"]
                v = pose_info["v"]
                z = pose_info["z"]

                cv2.circle(overlay, (u, v), 8, (0, 0, 255), -1)
                cv2.circle(overlay, (u, v), 8, (255, 255, 255), 2)
                cv2.drawMarker(
                    overlay,
                    (u, v),
                    (255, 255, 255),
                    cv2.MARKER_CROSS,
                    24,
                    2
                )

                cv2.putText(
                    overlay,
                    f"ID{obj_id} {z:.3f}m",
                    (u + 10, max(20, v - 10)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (0, 0, 255),
                    2
                )

        vis = overlay

        cv2.putText(
            vis,
            f"FPS:{fps:.1f}  {mode_text}",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.75,
            (0, 220, 0),
            2
        )

        cv2.putText(
            vis,
            "gray=YOLO all, white=nearest ROI, color=mask",
            (10, H - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1
        )

        cv2.imshow("YOLO11 + Depth ROI + Cutie", vis)
        cv2.waitKey(1)

        try:
            msg = self.bridge.cv2_to_imgmsg(vis, encoding="bgr8")
            msg.header.stamp = rospy.Time.now()
            msg.header.frame_id = self.camera_tf
            self.debug_img_pub.publish(msg)
        except Exception:
            pass

    def _process(self):
        if self.color is None or self.depth_m is None or self.K is None:
            return

        self.frame_count += 1

        img = self.color.copy()
        H, W = img.shape[:2]

        now = time.time()
        dt = max(now - self.prev_time, 1e-3)
        self.prev_time = now
        fps = 1.0 / dt

        # ------------------------------------------------------------
        # Cutie 沒開時：永遠用 YOLO + depth 顯示，方便單獨測試
        # ------------------------------------------------------------
        if not self.enable_cutie:
            candidates, result = self._detect_topk_by_depth(img)

            if len(candidates) == 0:
                rospy.logwarn_throttle(
                    5.0,
                    "[Pipeline] Cutie disabled: no valid YOLO+depth candidates."
                )
                self._draw_vis(
                    img,
                    result,
                    [],
                    {},
                    fps,
                    "CUTIE OFF - YOLO ONLY NO TARGET"
                )
                return

            masks_by_id = self._boxes_to_depth_masks(candidates, H, W)

            self._publish_poses(masks_by_id)
            self._draw_vis(
                img,
                result,
                candidates,
                masks_by_id,
                fps,
                "CUTIE OFF - YOLO ONLY"
            )
            return

        # ------------------------------------------------------------
        # Cutie 尚未成功初始化足夠次數前：
        # 持續用 YOLO segmentation + depth 找葉莖
        # 注意：不是程式啟動前 5 幀，而是成功找到 mask 的 5 幀
        # ------------------------------------------------------------
        if self.yolo_init_success_count < self.yolo_init_frames:
            candidates, result = self._detect_topk_by_depth(img)

            if len(candidates) == 0:
                rospy.logwarn_throttle(
                    5.0,
                    f"[Pipeline] Waiting for YOLO target. Success init {self.yolo_init_success_count}/{self.yolo_init_frames}."
                )
                self._draw_vis(
                    img,
                    result,
                    [],
                    {},
                    fps,
                    f"WAIT YOLO TARGET {self.yolo_init_success_count}/{self.yolo_init_frames}"
                )
                return

            masks_by_id = self._boxes_to_depth_masks(candidates, H, W)

            if len(masks_by_id) == 0:
                rospy.logwarn_throttle(
                    5.0,
                    f"[Pipeline] YOLO found candidates but no valid masks. Success init {self.yolo_init_success_count}/{self.yolo_init_frames}."
                )
                self._draw_vis(
                    img,
                    result,
                    candidates,
                    {},
                    fps,
                    f"WAIT VALID MASK {self.yolo_init_success_count}/{self.yolo_init_frames}"
                )
                return

            # 先畫出 YOLO 初始化畫面，避免 Cutie 初始化卡住時看不到畫面
            self._publish_poses(masks_by_id)
            self._draw_vis(
                img,
                result,
                candidates,
                masks_by_id,
                fps,
                f"YOLO INIT MASK {self.yolo_init_success_count + 1}/{self.yolo_init_frames}"
            )

            rospy.loginfo_throttle(
                1.0,
                f"[Cutie] Initializing... {self.yolo_init_success_count + 1}/{self.yolo_init_frames}"
            )

            cutie_masks = self.cutie.initialize(img, masks_by_id)

            if self.cutie.initialized:
                self.yolo_init_success_count += 1
                rospy.loginfo(
                    f"[Cutie] Init success count = {self.yolo_init_success_count}/{self.yolo_init_frames}"
                )

                if cutie_masks is not None and len(cutie_masks) > 0:
                    self._publish_poses(cutie_masks)
                    self._draw_vis(
                        img,
                        result,
                        candidates,
                        cutie_masks,
                        fps,
                        f"CUTIE INIT {self.yolo_init_success_count}/{self.yolo_init_frames}"
                    )
            else:
                rospy.logwarn_throttle(
                    2.0,
                    "[Cutie] initialize failed. Keep using YOLO until Cutie initializes."
                )

            return

        # ------------------------------------------------------------
        # 成功初始化 yolo_init_frames 次之後：
        # 停止 YOLO，只用 Cutie track
        # ------------------------------------------------------------
        rospy.loginfo_throttle(2.0, "[Cutie] Tracking only...")

        masks_by_id = self.cutie.track(img)

        if masks_by_id is not None and len(masks_by_id) > 0:
            self._publish_poses(masks_by_id)
            self._draw_vis(
                img,
                None,
                [],
                masks_by_id,
                fps,
                "CUTIE TRACK ONLY"
            )
            return

        rospy.logwarn_throttle(
            2.0,
            "[Cutie] No tracking output. Keeping display alive."
        )

        self._draw_vis(
            img,
            None,
            [],
            {},
            fps,
            "CUTIE TRACK LOST - DISPLAY ONLY"
        )


if __name__ == "__main__":
    try:
        node = Yolo11DepthCutieNode()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass
    except Exception as e:
        rospy.logerr(f"[Fatal] {e}")
        rospy.logerr(traceback.format_exc())
        raise