#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ.setdefault("ULTRALYTICS_NO_INSTALL", "1")

import rospy
import cv2
import numpy as np
import time

from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import PoseStamped, Point, Quaternion
from cv_bridge import CvBridge
from ultralytics import YOLO

try:
    import tf
    HAS_TF = True
except ImportError:
    HAS_TF = False


class SegRootTrackerNode:
    def __init__(self):
        rospy.init_node('yolo_tracker_node', anonymous=False)
        self.bridge = CvBridge()
        gp = lambda k, d: rospy.get_param("~" + k, d)

        self.camera_tf    = gp("camera_tf",    "camera_color_optical_frame")
        self.stem_tf_name = gp("stem_tf_name", "stem")
        self.seg_model    = gp("seg_model",    "")
        self.seg_conf     = float(gp("seg_conf",  0.30))
        self.det_imgsz    = int(gp("det_imgsz",   640))
        self.cls_stem     = int(gp("cls_stem",    1))
        
        self.tracker_type = gp("tracker_type", "bytetrack.yaml")

        # ── 深度指紋 ──────────────────────────────────────────
        self.depth_tol    = float(gp("depth_tol",    0.08))
        self.depth_ema    = float(gp("depth_ema",    0.10))
        self.depth_roi_r  = float(gp("depth_roi_r",  0.5))
        self.depth_min_px = int(gp("depth_min_px",   15))

        # ── 平滑係數 ──────────────────────────────────────────
        self.alpha        = float(gp("alpha",        0.25))
        self.root_2d_alpha = float(gp("root_2d_alpha", 0.20))

        self.lost_buffer_sec = float(gp("lost_buffer_sec", 2.5))

        # ── 狀態 ──────────────────────────────────────────────
        self.is_tracking      = False
        self.last_seen_time   = time.time()
        self.last_root_2d     = None   
        self.last_root_2d_raw = None   
        self.last_root_3d     = None
        self.last_bbox        = None
        self.z_lock           = None

        # ── 模型 ──────────────────────────────────────────────
        rospy.loginfo(f"[StemTracker] Loading: {self.seg_model}")
        self.seg = YOLO(self.seg_model, task="segment")
        dummy = np.zeros((self.det_imgsz, self.det_imgsz, 3), np.uint8)
        self.seg.predict(source=dummy, imgsz=self.det_imgsz, device=0, verbose=False)
        rospy.loginfo("[StemTracker] Warmup done.")

        self.tf_br    = tf.TransformBroadcaster() if HAS_TF else None
        self.pose_pub = rospy.Publisher("/stem_root_pose", PoseStamped, queue_size=1)

        self.K = None; self.depth_m = None; self.color = None

        rospy.Subscriber("/camera/color/camera_info", CameraInfo, self._info_cb, queue_size=1)
        rospy.Subscriber("/camera/aligned_depth_to_color/image_raw", Image, self._depth_cb, queue_size=1)
        rospy.Subscriber("/camera/color/image_raw", Image, self._image_cb, queue_size=1, buff_size=2**24)

        self.prev_time = time.time()
        rospy.loginfo("[StemTracker] Ready.")

    def _info_cb(self, msg):
        if self.K is None:
            self.K = np.array([[msg.K[0], 0, msg.K[2]],
                               [0, msg.K[4], msg.K[5]],
                               [0, 0, 1]], dtype=np.float64)

    def _depth_cb(self, msg):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, "passthrough").astype(np.float32)
            self.depth_m = d * 0.001 if d.max() > 10 else d
        except Exception:
            pass

    def _image_cb(self, msg):
        try:
            self.color = self.bridge.imgmsg_to_cv2(msg, "bgr8")
            self._process()
        except Exception:
            pass

    def _bbox_depth(self, xyxy):
        if self.depth_m is None: return None
        x1, y1, x2, y2 = map(int, xyxy)
        H, W = self.depth_m.shape[:2]
        x1, x2 = np.clip(x1, 0, W-1), np.clip(x2, 0, W-1)
        y1, y2 = np.clip(y1, 0, H-1), np.clip(y2, 0, H-1)
        if x2 <= x1 or y2 <= y1: return None
        
        r = self.depth_roi_r
        bw, bh = x2-x1, y2-y1
        cx1, cx2 = int(x1 + (1-r)*0.5*bw), int(x2 - (1-r)*0.5*bw)
        cy1, cy2 = int(y1 + (1-r)*0.5*bh), int(y2 - (1-r)*0.5*bh)
        
        roi = self.depth_m[cy1:cy2, cx1:cx2]
        vals = roi[(roi > 0.05) & (roi < 4.0)]
        if vals.size < self.depth_min_px: return None
        return float(np.median(vals))

    def _update_z_lock(self, z):
        if z is None: return
        if self.z_lock is None:
            self.z_lock = z
        else:
            self.z_lock = (1 - self.depth_ema) * self.z_lock + self.depth_ema * z

    def _extract_root(self, mask_bool):
        if self.depth_m is None: return None, None, mask_bool

        m = (mask_bool.astype(np.uint8) * 255)
        m = cv2.erode(m, np.ones((11, 11), np.uint8), iterations=1)
        if cv2.countNonZero(m) < 50: return None, None, mask_bool

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if num_labels > 1:
            largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
            m = (labels == largest).astype(np.uint8) * 255

        v, u = np.where(m > 0)
        if len(v) < 30: return None, None, mask_bool

        z = self.depth_m[v, u]
        valid = (z > 0.05) & (z < 4.0)
        if valid.sum() < 10: return None, None, mask_bool

        u, v, z = u[valid], v[valid], z[valid]
        sort_idx = np.argsort(z)
        z_sorted = z[sort_idx]
        
        cluster_end = len(z_sorted)
        for i in range(1, len(z_sorted)):
            if z_sorted[i] - z_sorted[i-1] > 0.08:
                cluster_end = i
                break
        fg = sort_idx[:cluster_end]
        if len(fg) < 10: return None, None, mask_bool

        u_fg, v_fg, z_fg = u[fg], v[fg], z[fg]
        bot = np.argsort(v_fg)[::-1][:30]
        fu = int(np.median(u_fg[bot]))
        fv = int(np.median(v_fg[bot]))
        fz = float(np.median(z_fg[bot]))

        fx, fy = self.K[0,0], self.K[1,1]
        cx, cy = self.K[0,2], self.K[1,2]
        return (np.array([(fu-cx)*fz/fx, (fv-cy)*fz/fy, fz]), (fu, fv), m > 0)

    def _smooth_root_2d(self, raw_2d):
        if self.last_root_2d is None: return raw_2d
        a = self.root_2d_alpha
        su = int(a * raw_2d[0] + (1 - a) * self.last_root_2d[0])
        sv = int(a * raw_2d[1] + (1 - a) * self.last_root_2d[1])
        return (su, sv)

    def _process(self):
        if self.color is None or self.K is None or self.depth_m is None:
            return

        img = self.color.copy()
        H, W = img.shape[:2]
        now = time.time()
        dt  = max(now - self.prev_time, 1e-3)
        self.prev_time = now

        res = self.seg.track(
            img, imgsz=self.det_imgsz, conf=self.seg_conf,
            persist=True, tracker=self.tracker_type,
            verbose=False, classes=[self.cls_stem]
        )[0]

        candidates = []
        n = len(res.masks.xy) if res.masks is not None else 0
        for i in range(n):
            bbox   = res.boxes.xyxy[i].cpu().numpy()
            z_bbox = self._bbox_depth(bbox)
            if z_bbox is None: continue

            poly = res.masks.xy[i]
            mask = np.zeros((H, W), dtype=np.uint8)
            cv2.fillPoly(mask, [np.int32(poly)], 1)

            r3d, r2d, clean_mask = self._extract_root(mask.astype(bool))

            if r2d is not None and r3d is not None:
                candidates.append({
                    'bbox':   bbox,
                    'z_bbox': z_bbox,
                    'root_2d': r2d,
                    'root_3d': r3d,
                    'mask':   clean_mask,
                })

        # ── 📌 終極策略：空間硬鎖定 + 防向上跳躍 ─────────
        best_cand = None
        if candidates:
            if self.is_tracking and self.last_root_3d is not None and self.last_root_2d_raw is not None:
                # 追蹤半徑：只信任上一幀 3D 座標 8 公分內的目標 (防止跳到別根葉莖)
                tracking_radius = 0.08  
                valid_neighbors = []
                
                for c in candidates:
                    # 1. 計算 3D 物理距離
                    dist_3d = np.linalg.norm(c['root_3d'] - self.last_root_3d)
                    
                    # 2. 防往上跳機制：計算 2D 畫面 Y 軸 (v) 的變化
                    # v 值變小代表在畫面上「往上移動」
                    v_diff = self.last_root_2d_raw[1] - c['root_2d'][1]
                    
                    # 條件：距離在 8 公分內，且「絕對不可以突然往上跳超過 40 pixels」
                    if dist_3d <= tracking_radius and v_diff < 40:
                        valid_neighbors.append((dist_3d, c))

                if valid_neighbors:
                    # 在合法範圍內，選 3D 距離最近的死守！
                    valid_neighbors.sort(key=lambda x: x[0])
                    best_cand = valid_neighbors[0][1]

            # --- 【切換新目標機制】 ---
            # 如果沒有鎖定對象 (可能目標離開視野，或是被上面的防跳躍機制擋下了)
            if best_cand is None:
                # 找出全場最淺的 Z
                min_z = min(c['root_3d'][2] for c in candidates)
                z_margin = 0.05 
                
                # 找出差不多深的「前排」候選者
                front_candidates = [c for c in candidates if c['root_3d'][2] <= min_z + z_margin]
                
                # 從前排裡面，挑選畫面位置最低的 (v 值最大)
                front_candidates.sort(key=lambda c: c['root_2d'][1], reverse=True)
                best_cand = front_candidates[0]

                rospy.loginfo(f"[Tracker] 重新鎖定目標 (最近且最低): Z={best_cand['root_3d'][2]:.3f}m")
                # 發生目標切換，重置平滑器，讓紅點瞬移
                self.last_root_3d = None
                self.last_root_2d = None
                self.last_root_2d_raw = None

            self.is_tracking = True

        # ── 視覺化 + 發布 ─────────────────────────────────────
        vis = img.copy()

        # 【修正】：無論有沒有鎖定目標，一律先畫出所有被 YOLO 偵測到的葉莖細灰框
        if res.boxes is not None:
            for i in range(len(res.boxes.xyxy)):
                bb = res.boxes.xyxy[i].cpu().numpy()
                cv2.rectangle(vis, (int(bb[0]), int(bb[1])), (int(bb[2]), int(bb[3])), (100, 100, 100), 1)

        if best_cand is not None:
            r3d = best_cand['root_3d'].copy()
            if self.last_root_3d is not None:
                r3d = self.alpha * r3d + (1 - self.alpha) * self.last_root_3d

            raw_2d    = best_cand['root_2d']
            smooth_2d = self._smooth_root_2d(raw_2d)

            self.last_root_3d     = r3d
            self.last_root_2d     = smooth_2d   
            self.last_root_2d_raw = raw_2d       
            self.last_bbox        = best_cand['bbox'].copy()
            self.last_seen_time   = now
            self._update_z_lock(best_cand['z_bbox'])

            u, v = smooth_2d

            # seg mask 半透明黃色 (已加深)
            overlay = vis.copy()
            overlay[best_cand['mask']] = np.clip(
                overlay[best_cand['mask']] * 0.3 +
                np.array([0, 255, 255]) * 0.7, 0, 255
            ).astype(np.uint8)
            vis = overlay

            # 將被鎖定的葉莖畫上亮白色的框，讓它從細灰框中凸顯出來
            x1, y1, x2, y2 = map(int, best_cand['bbox'])
            cv2.rectangle(vis, (x1,y1), (x2,y2), (255,255,255), 2)

            cv2.circle(vis, (u, v), 12, (0, 0, 255), -1)
            cv2.circle(vis, (u, v), 12, (255,255,255), 2)
            cv2.drawMarker(vis, (u,v), (255,255,255), cv2.MARKER_CROSS, 30, 2)
            cv2.putText(vis, f"Z:{r3d[2]:.3f} m", (u+16, v-12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,255), 2)

            bx, by, bw, bh = 10, H-40, 200, 12
            z_ratio = float(np.clip((self.z_lock - 0.1) / 3.9, 0, 1))
            cv2.rectangle(vis, (bx,by), (bx+bw, by+bh), (40,40,40), -1)
            cv2.rectangle(vis, (bx,by), (bx+int(bw*z_ratio), by+bh), (0,180,120), -1)
            tol_px = int(bw * self.depth_tol / 3.9)
            cx_bar = bx + int(bw*z_ratio)
            cv2.rectangle(vis,
                          (max(bx, cx_bar-tol_px), by),
                          (min(bx+bw, cx_bar+tol_px), by+bh),
                          (0,220,220), 1)
            cv2.putText(vis, f"Z_lock={self.z_lock:.3f}m (Spatial Lock)",
                        (bx, by-4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,220,220), 1)

            cv2.line(vis, (W//2-25,H//2), (W//2+25,H//2), (180,180,180), 1)
            cv2.line(vis, (W//2,H//2-25), (W//2,H//2+25), (180,180,180), 1)

            fx, fy = self.K[0,0], self.K[1,1]
            cx2, cy2 = self.K[0,2], self.K[1,2]
            fz = float(r3d[2])
            pub_x = (u - cx2) * fz / fx
            pub_y = (v - cy2) * fz / fy

            ps = PoseStamped()
            ps.header.stamp    = rospy.Time.now()
            ps.header.frame_id = self.camera_tf
            ps.pose.position   = Point(pub_x, pub_y, fz)
            ps.pose.orientation = Quaternion(0,0,0,1)
            self.pose_pub.publish(ps)
            if HAS_TF and self.tf_br:
                self.tf_br.sendTransform(
                    (pub_x, pub_y, fz),
                    (0,0,0,1), rospy.Time.now(),
                    self.stem_tf_name, self.camera_tf)

            status_text  = "TRACKING (LOCKED)"
            status_color = (0, 220, 0)

        else:
            if now - self.last_seen_time > self.lost_buffer_sec:
                self.is_tracking      = False
                self.last_root_3d     = None
                self.last_root_2d     = None
                self.last_root_2d_raw = None
                self.last_bbox        = None
                self.z_lock           = None

            if self.last_root_2d is not None:
                cv2.circle(vis, self.last_root_2d, 12, (120,120,120), 2)
                cv2.putText(vis, "WAITING...",
                            (self.last_root_2d[0]+16, self.last_root_2d[1]-12),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120,120,120), 2)

            status_text  = "LOST" if self.is_tracking else "SEARCHING"
            status_color = (0, 100, 255)

        fps = 1.0 / dt
        cv2.putText(vis, f"FPS:{fps:.1f}  {status_text}",
                    (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, status_color, 2)
        cv2.imshow("Stem Tracker", vis)
        cv2.waitKey(1)


if __name__ == "__main__":
    node = SegRootTrackerNode()
    rospy.spin()