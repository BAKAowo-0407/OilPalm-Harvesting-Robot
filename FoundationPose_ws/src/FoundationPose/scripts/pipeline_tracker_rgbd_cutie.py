#!/home/haha/anaconda3/envs/foundationpose/bin/python3
# -*- coding: utf-8 -*-
"""獨立實驗版：YOLO ROI -> segmentation -> Cutie -> RGB-D 切割點。
由使用者提供的 pipeline_tracker.py 保留偵測、分割、視窗及 TF 工具。
不 import / 初始化 FoundationPose，不改動舊節點。詳見 README_zh-TW.md。
"""
import os
import sys
import math
import time
import threading
import numpy as np
import cv2
import torch
import rospy
import tf
import torchvision.transforms.functional as F
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point, Quaternion, Twist
from std_msgs.msg import Bool
from cv_bridge import CvBridge
from forklift_msg.msg import Confidence, Detection
from ultralytics import YOLO, SAM, FastSAM


class RGBDCutiePipelineTracker:
    def yolo_backend_info(self,detector):
        """獲取 YOLO 模型當前運行的硬體後端資訊 (PyTorch / ONNXRuntime)"""
        info = {"engine": None, "torch_device": None, "ort_providers": None}
        m = getattr(detector, "model", None)
        if m is None:
            return info
        info["engine"] = str(getattr(m, "backend", getattr(m, "engine", "")))
        try:
            if hasattr(m, "parameters"):
                p = next(m.parameters(), None)
                if p is not None:
                    info["torch_device"] = str(p.device)
        except Exception:
            pass
        sess = None
        for attr in ("session", "ort_session", "session_ort"):
            s = getattr(m, attr, None)
            if s is not None:
                sess = s; break
        if sess is not None:
            try:
                info["ort_providers"] = list(sess.get_providers())
            except Exception:
                pass
        else:
            prov = getattr(m, "providers", None)
            if prov is not None:
                info["ort_providers"] = list(prov)
        return info


    def yolo_uses_gpu(self,detector):
        """判斷 YOLO 是否成功使用 GPU 加速"""
        info = self.yolo_backend_info(detector)
        eng = (info["engine"] or "").lower()
        dev = (info["torch_device"] or "").lower()
        prov = info["ort_providers"] or []
        if any("CUDAExecutionProvider" == p for p in prov):
            return True, f"engine={eng or 'onnxruntime'} providers={prov}"
        if "tensorrt" in eng:
            return True, f"engine={eng}"
        if dev.startswith("cuda"):
            return True, f"engine={eng or 'pytorch'} device={dev}"
        return False, f"engine={eng or 'unknown'} providers={prov or 'None'} device={dev or 'None'}"


    def load_detector(self, model_path: str):
        """載入 YOLO 權重檔，支援 .pt 與 .onnx 格式"""
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f"detector model not found: {model_path}")
        def _onnx_sibling(p):
            frond, ext = os.path.splitext(p)
            return frond + ".onnx"
        ext = os.path.splitext(model_path)[1].lower()
        det_device = "cpu"
        if ext == ".pt":
            rospy.loginfo(f"[YOLO Loader] Loading PyTorch (.pt): {model_path}")
            try:
                det = YOLO(model_path)
                if torch.cuda.is_available():
                    try:
                        det.to("cuda:0"); det_device = 0
                        return det, det_device
                    except Exception as ge:
                        rospy.logwarn(f"[YOLO Loader] PT move to GPU failed: {ge}. Will try PT on CPU.")
                else:
                    rospy.logwarn("[YOLO Loader] No CUDA available; PT will run on CPU.")
                try:
                    det.to("cpu"); det_device = "cpu"
                    return det, det_device
                except Exception as ce:
                    rospy.logwarn(f"[YOLO Loader] PT on CPU failed: {ce}")
            except Exception as e:
                rospy.logwarn(f"[YOLO Loader] PT load failed: {e}")
            onnx_fallback = _onnx_sibling(model_path)
            if os.path.isfile(onnx_fallback):
                det, det_device = self._load_onnx_with_gpu_fallback(onnx_fallback)
                return det, det_device
            else:
                raise RuntimeError(f"Failed to load PT '{model_path}' and no sibling ONNX found.")
        elif ext == ".onnx":
            det, det_device = self._load_onnx_with_gpu_fallback(model_path)
            return det, det_device
        else:
            raise ValueError(f"Unsupported detector extension: {ext}. Use .pt or .onnx")


    def _load_onnx_with_gpu_fallback(self, onnx_path: str):
        """強制讓 ONNXRuntime 嘗試使用 CUDA Provider"""
        det = YOLO(onnx_path, task="detect")
        sess = None
        for attr in ("session","ort_session","session_ort"):
            s = getattr(det.model, attr, None)
            if s is not None:
                sess = s; break
        device_hint = 0 if torch.cuda.is_available() else "cpu"
        device_desc = "cuda" if device_hint == 0 else "cpu"
        if sess is not None:
            try:
                provs = list(sess.get_providers())
            except Exception:
                provs = []

            if "CUDAExecutionProvider" not in provs:
                try:
                    sess.set_providers(["CUDAExecutionProvider","CPUExecutionProvider"])
                    provs = list(sess.get_providers())
                except Exception:
                    pass

            if "CUDAExecutionProvider" in provs:
                device_hint = 0
                device_desc = f"ORT CUDA providers={provs}"
            else:
                device_hint = "cpu"
                device_desc = f"ORT CPU providers={provs}"

        rospy.loginfo(f"[YOLO Loader] ONNX runtime: {device_desc}")
        return det, device_hint


    def clip_xyxy(self, xyxy, W, H):
        """限制 BBox 不得超出影像邊界"""
        if xyxy is None:
            return None
        x1, y1, x2, y2 = map(float, xyxy)
        return np.array([max(0,x1), max(0,y1), min(W-1,x2), min(H-1,y2)], dtype=np.float32)


    def rect_to_mask(self, depth, xyxy, expand=0.0):
        """將 2D BBox 轉換為粗略的布林遮罩 (Fallback 用)"""
        if xyxy is None: return None
        H, W = depth.shape[:2]
        x1,y1,x2,y2 = xyxy.astype(np.int32)
        w,h = max(1,x2-x1), max(1,y2-y1)
        x1 = max(0, int(x1 - w*expand))
        y1 = max(0, int(y1 - h*expand))
        x2 = min(W-1, int(x2 + w*expand))
        y2 = min(H-1, int(y2 + h*expand))
        m = np.zeros((H,W), dtype=bool)
        m[y1:y2, x1:x2] = True
        return m


    def yolo_det_all(self, detector: YOLO, img_bgr, imgsz=640, conf=0.25):
        """
        執行 YOLO 純偵測，回傳所有物件的 BBox、信心度、類別與 dummy IDs。

        重要設計：
        - 不使用 detector.track()。
        - 不使用 ByteTrack / BoT-SORT / 任何 YOLO tracker。
        - YOLO 只負責 CRUISING 階段的重新偵測與初始化。
        - Fruit 後續追蹤交給 FoundationPose.track_one()；Stem mode 1~3 交給 Cutie，mode 4 交給 SAM2 tracker。
        - ids 全部填 -1，避免後續邏輯依賴 YOLO tracker ID。
        """
        empty = (
            np.empty((0, 4), np.float32),
            np.empty((0,), np.float32),
            np.empty((0,), np.int32),
            np.empty((0,), np.int32),
        )

        if img_bgr is None:
            return empty

        try:
            r = detector.predict(
                source=img_bgr,
                imgsz=imgsz,
                conf=conf,
                device=self.det_device,
                verbose=False
            )[0]
        except Exception as e:
            rospy.logwarn_throttle(1.0, f"[YOLO] predict failed: {e}")
            return empty

        if r.boxes is None or len(r.boxes) == 0:
            return empty

        xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        sc = r.boxes.conf.cpu().numpy().astype(np.float32)
        cl = r.boxes.cls.cpu().numpy().astype(np.int32)

        H, W = img_bgr.shape[:2]
        x1, y1, x2, y2 = xyxy[:, 0], xyxy[:, 1], xyxy[:, 2], xyxy[:, 3]
        bw, bh = x2 - x1, y2 - y1

        valid = (
            np.isfinite(xyxy).all(axis=1) &
            np.isfinite(sc) &
            (bw > 1.0) &
            (bh > 1.0) &
            (x2 > 0) &
            (y2 > 0) &
            (x1 < W - 1) &
            (y1 < H - 1)
        )

        if not np.any(valid):
            return empty

        xyxy = xyxy[valid]
        sc = sc[valid]
        cl = cl[valid]
        ids = np.full((len(cl),), -1, dtype=np.int32)

        return xyxy, sc, cl, ids


    def _bbox_depth_distance_m(self, bbox_xyxy, depth_m, sample_ratio=0.35, min_valid=30, use="median", z_min=0.05, z_max=10.0):
        """計算 BBox 區域內的代表深度值 (過濾邊緣雜訊)"""
        if depth_m is None: return None
        x1, y1, x2, y2 = bbox_xyxy
        H, W = depth_m.shape[:2]
        x1, x2 = int(np.clip(x1, 0, W - 1)), int(np.clip(x2, 0, W - 1))
        y1, y2 = int(np.clip(y1, 0, H - 1)), int(np.clip(y2, 0, H - 1))
        if x2 <= x1 or y2 <= y1: return None

        bw, bh = x2 - x1, y2 - y1
        cx1 = int(x1 + (1 - sample_ratio) * 0.5 * bw)
        cx2 = int(x2 - (1 - sample_ratio) * 0.5 * bw)
        cy1 = int(y1 + (1 - sample_ratio) * 0.5 * bh)
        cy2 = int(y2 - (1 - sample_ratio) * 0.5 * bh)

        roi = depth_m[cy1:cy2, cx1:cx2]
        if roi.size == 0: return None
        vals = roi[(roi > z_min) & (roi < z_max)]
        if vals.size < min_valid: return None
        return float(np.min(vals)) if use == "min" else float(np.median(vals))


    def _select_nearest_depth_from_indices(self,xyxy,scores,candidate_indices):
        best_i = None
        best_depth = float("inf")

        for i in candidate_indices:
            depth = self._bbox_depth_median(xyxy[i])

            if depth is not None and depth < best_depth:
                best_depth = depth
                best_i = int(i)

        if best_i is not None:
            return best_i

        # 全部沒有有效深度時用 confidence。
        return int(max(candidate_indices,key=lambda i: float(scores[i])))


    def select_yolo_bbox(self, xyxy, scores, classes, img_shape, prefer_cls=None, select_mode="score", conf_th=0.0):
        """根據策略 (最高分、最置中、深度最近) 挑選最佳的 YOLO 偵測框"""
        if xyxy is None or len(xyxy) == 0: return None, None
        H, W = img_shape[:2]
        idx = np.arange(len(xyxy))
        if prefer_cls is not None:
            idx = idx[classes == prefer_cls]
        if idx.size == 0: return None, None

        xyxy_f = xyxy[idx]
        scores_f = scores[idx]

        if conf_th is not None and conf_th > 0:
            keep = scores_f >= float(conf_th)
            if not np.any(keep): return None, None
            xyxy_f = xyxy_f[keep]
            scores_f = scores_f[keep]

        if select_mode == "score":
            j = int(np.argmax(scores_f))
            return xyxy_f[j], float(scores_f[j])
        elif select_mode == "middle":
            cx_img = W * 0.5
            cy_img = H * 0.5
            contains_center = []
            center_distances = []

            for i, bb in enumerate(xyxy_f):
                x1, y1, x2, y2 = map(float, bb)

                cx = 0.5 * (x1 + x2)
                cy = 0.5 * (y1 + y2)

                d = math.hypot(cx - cx_img,cy - cy_img)
                center_distances.append(d)

                if (x1 <= cx_img <= x2 and y1 <= cy_img <= y2):
                    contains_center.append(i)

            # 第一順位：包含畫面中心的 bbox。
            if contains_center:
                best_j = self._select_nearest_depth_from_indices(xyxy_f,scores_f,contains_center)

                return xyxy_f[best_j], float(scores_f[best_j])

            # 沒有 bbox 包含中心：
            # 找最靠近中心的一組候選。
            min_dist = min(center_distances)

            tie_px = float(getattr(self, "middle_depth_tie_px", 40.0))

            middle_candidates = [i for i, d in enumerate(center_distances)if d <= min_dist + tie_px]

            best_j = self._select_nearest_depth_from_indices(xyxy_f,scores_f,middle_candidates)

            return xyxy_f[best_j], float(scores_f[best_j])
        elif select_mode == "nearest_depth":
            depth_m = getattr(self, "depth_m", None)
            if depth_m is None:
                j = int(np.argmax(scores_f))
                return xyxy_f[j], float(scores_f[j])
            best_dist, best_j = 1e18, -1
            z_max = self.stem_depth_max
            for i, bb in enumerate(xyxy_f):
                distance = self._bbox_depth_distance_m(bb, depth_m, z_max=z_max)
                if distance is not None and distance < best_dist:
                    best_dist, best_j = distance, i
            if best_j >= 0:
                return xyxy_f[best_j], float(scores_f[best_j])
            j = int(np.argmax(scores_f))
            return xyxy_f[j], float(scores_f[j])
        else:
            j = int(np.argmax(scores_f))
            return xyxy_f[j], float(scores_f[j])


    def get_mask_by_mode(self, bgr, xyxy, mode, target_cls=None, allow_bbox_fallback=True):
        """
        根據指定的管線編號，從 YOLO BBox 提示中提取高精度 Mask：
        mode 1: SAM (Segment Anything Model)
        mode 2: SAM2 (Segment Anything 2)
        mode 3: FastSAM (Fast Segment Anything)
        mode 4: YOLO11-seg (YOLOv11 內建分割)
        """
        if xyxy is None: return np.zeros(bgr.shape[:2], dtype=bool)
        
        # 模式 4: 交由 YOLO-seg 處理
        if mode == 4:
            return self.seg_mask_from_yolo_seg(bgr, xyxy, target_cls)
        
        # 模式 1~3: 取得對應的 SAM Prompt 模型
        model = self.prompt_models.get(mode)
        if model is None:
            if not allow_bbox_fallback:
                return np.zeros(bgr.shape[:2], dtype=bool)
            return np.zeros(bgr.shape[:2], dtype=bool)
            
        x1, y1, x2, y2 = xyxy.astype(int)
        H, W = bgr.shape[:2]
        try:
            # 將 BBox 轉為 Prompt 餵給 SAM 家族模型
            results = model(bgr, bboxes=[[x1, y1, x2, y2]], imgsz=self.det_imgsz, device=self.det_device, verbose=False)
            if results and results[0].masks is not None:
                m = results[0].masks.data.cpu().numpy()
                if m.size > 0:
                    m2 = m[0] if m.ndim == 3 else m
                    # SAM 輸出的 mask 解析度可能與原圖不同，需要做 INTER_NEAREST 放縮
                    if m2.shape != (H, W):
                        m2 = cv2.resize(m2.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
                    return (m2 > 0).astype(bool)
        except Exception as e:
            rospy.logwarn(f"[PromptModel Mode {mode}] inference error: {e}")
            
        # 嚴格候選驗證不得把矩形框冒充成物件遮罩。
        if not allow_bbox_fallback:
            return np.zeros(bgr.shape[:2], dtype=bool)
        return np.zeros(bgr.shape[:2], dtype=bool)


    def _overlay_mask(self, img_bgr, mask_bool, alpha=0.45, color=(0, 0, 255)):
        if mask_bool is None: return img_bgr
        vis = img_bgr.copy()
        if mask_bool.dtype != np.uint8:
            m = (mask_bool.astype(np.uint8) * 255)
        else:
            m = mask_bool
        color_img = np.zeros_like(vis)
        color_img[:] = color
        color_img = cv2.bitwise_and(color_img, color_img, mask=m)
        vis = cv2.addWeighted(vis, 1.0, color_img, alpha, 0)
        return vis


    def _draw_rect(self, img, xyxy, color=(0, 255, 255), thick=2, label=None):
        if xyxy is None: return img
        x1, y1, x2, y2 = [int(t) for t in xyxy]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thick)
        if label is not None:
            cv2.putText(img, label, (x1, max(0, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
        return img


    def _class_name(self, cls_id: int) -> str:
        names = getattr(self.detector, "names", {})
        try:
            if isinstance(names, dict):
                return str(names.get(int(cls_id), int(cls_id)))
            return str(names[int(cls_id)])
        except Exception:
            return str(int(cls_id))


    def draw_yolo_detections(self, img_bgr, xyxy_all, sc_all, cl_all, selected_xyxy=None, target_cls=None):
        """
        顯示指定類別的 YOLO 偵測框。
        target_cls:
            None 顯示全部類別
            self.cls_bunch 只顯示果串
            self.cls_stem 只顯示葉莖
        """
        if img_bgr is None or xyxy_all is None:
            return img_bgr
        vis = img_bgr
        selected = (
            None
            if selected_xyxy is None
            else np.asarray(selected_xyxy, dtype=np.float32)
        )

        for bb, score, cls_id in zip(xyxy_all, sc_all, cl_all):
            # 只畫指定類別
            if target_cls is not None and int(cls_id) != int(target_cls):
                continue

            bb = self.clip_xyxy(bb,vis.shape[1],vis.shape[0],)

            is_selected = (
                selected is not None
                and np.allclose(bb, selected, atol=2.0)
            )
            # 原本學長的樣式
            #color = (0, 255, 255) if is_selected else (0, 255, 0)

            # 老師要的樣式
            color = (0, 255, 0) if is_selected else (0, 255, 255)

            thick = 3 if is_selected else 2
            label = (
                f"{self._class_name(int(cls_id))} "
                f"{float(score):.2f}"
            )

            self._draw_rect(vis,bb,color=color,thick=thick,label=label,)

        return vis


    def seg_mask_from_yolo_seg(self, bgr, xyxy, target_cls=None):
        """利用 YOLO-Seg 輸出高精度的畫素分割"""
        H, W = bgr.shape[:2]
        if xyxy is None: return np.zeros((H, W), dtype=bool)
        x1, y1, x2, y2 = xyxy.astype(np.int32)
        w, h = max(1, x2 - x1), max(1, y2 - y1)
        cx1 = max(0, int(x1 - w * self.roi_expand)); cy1 = max(0, int(y1 - h * self.roi_expand))
        cx2 = min(W - 1, int(x2 + w * self.roi_expand)); cy2 = min(H - 1, int(y2 + h * self.roi_expand))

        if self.seg_detector is None: return np.zeros(bgr.shape[:2], dtype=bool)

        try:
            pred_kwargs = {"source": bgr, "imgsz": self.seg_imgsz, "conf": self.det_conf, "device": self.det_device, "verbose": False}
            if target_cls is not None: pred_kwargs["classes"] = [int(target_cls)]
            r = self.seg_detector.predict(**pred_kwargs)[0]
            if r.masks is None or len(r.masks.xy) == 0: return np.zeros(bgr.shape[:2], dtype=bool)

            best_mask, best_score = None, -1.0
            for poly in r.masks.xy:
                if len(poly) < 3: continue
                mm_bin = np.zeros((H, W), dtype=np.uint8)
                cv2.fillPoly(mm_bin, [np.int32(poly)], 1)
                mm_bin = mm_bin.astype(bool)
                inter = mm_bin[cy1:cy2, cx1:cx2].sum()
                score = float(inter / (mm_bin.sum() + 1e-6))
                if score > best_score:
                    best_score = score
                    best_mask = mm_bin
            if best_mask is None or best_score < 0.1: return np.zeros(bgr.shape[:2], dtype=bool)
            return best_mask
        except Exception as e:
            return np.zeros(bgr.shape[:2], dtype=bool)


    def _backproject_uvz(self, u, v, z):
        """將 pixel + depth 反投影到 camera_color_optical_frame。"""
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        x = (float(u) - cx) * float(z) / fx
        y = (float(v) - cy) * float(z) / fy
        return np.array([x, y, float(z)], dtype=np.float64)


    def _normalize_vec(self, v, fallback):
        v = np.asarray(v, dtype=np.float64)
        n = np.linalg.norm(v)
        if n < 1e-9 or not np.isfinite(n):
            return np.asarray(fallback, dtype=np.float64)
        return v / n


    def _bbox_depth_median(self, bbox_xyxy, depth_m=None):
        """回傳 bbox 中央區域的 median depth；若沒有有效深度則回傳 None。"""
        if depth_m is None:
            depth_m = getattr(self, "depth_m", None)

        if depth_m is None or bbox_xyxy is None:
            return None

        z_max = self.stem_depth_max
        return self._bbox_depth_distance_m(
            bbox_xyxy, depth_m,
            sample_ratio=0.45, min_valid=20, use="median",
            z_min=0.05, z_max=z_max
        )


    def _open_window(self, name, pos_xy, init_size, is_rgb=True):
        w, h = init_size
        try: cv2.destroyWindow(name)
        except Exception: pass
        # print(f"準備建立視窗: {name}")
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        # print(f"視窗建立成功: {name}")
        cv2.resizeWindow(name, int(w), int(h))
        cv2.moveWindow(name, int(pos_xy[0]), int(pos_xy[1]))
        if is_rgb:
            self._rgb_win_created = True; self._rgb_win_sized = False
        else:
            self._depth_win_created = True; self._depth_win_sized = False


    def window_create(self):
        if self.show_rgb_win and not self._rgb_win_created:
            self._open_window(self.rgb_win_name, self.rgb_win_xy, self._rgb_initial_size, is_rgb=True)
        if self.show_depth_win and not self._depth_win_created:
            self._open_window(self.depth_win_name, self.depth_win_xy, self._depth_initial_size, is_rgb=False)


    def broadcast_transform_and_pose(self, T: np.ndarray, which: str, parent: str):
        child = self.bunch_name if which.lower() == "fruit" else self.stem_name
        t = (float(T[0, 3]), float(T[1, 3]), float(T[2, 3]))
        qx, qy, qz, qw = tf.transformations.quaternion_from_matrix(T)
        self.tf_broadcaster.sendTransform(t, (qx, qy, qz, qw), rospy.Time.now(), child, parent)


    def cmd_vel_callback(self, msg: Twist):
        """讀取 ROS 車體線速度與角速度"""
        self.current_twist = msg


    def get_predicted_stem_pos(self, now):
        """利用 TF Tree 自動將歷史相機點轉到車體系，扣除車體位移後再轉回相機系"""
        if self.last_stem_3d_pos is None or self.last_stem_time is None:
            return None
            
        dt = (now - self.last_stem_time).to_sec()
        if dt <= 0: return self.last_stem_3d_pos

        # 讀取車體速度
        vx = self.current_twist.linear.x
        vy = self.current_twist.linear.y
        wz = self.current_twist.angular.z

        parent_frame = self.camera_tf if self.camera_tf else "camera_color_optical_frame"

        try:
            # 從 TF 樹直接動態查詢相機相對於機器人中心的安裝姿態
            # 這會自動吸收相機裝在左邊、右邊、正裝或倒裝的所有物理狀態
            self.tf_listener.waitForTransform('base_link', parent_frame, rospy.Time(0), rospy.Duration(0.1))
            (trans, rot) = self.tf_listener.lookupTransform('base_link', parent_frame, rospy.Time(0))
            
            # 建立相機到車體系的 4x4 轉換矩陣
            T_b_c = tf.transformations.quaternion_matrix(rot)
            T_b_c[0:3, 3] = trans
            
            # 1. 將上一幀在相機系下的 3D 座標轉換到車體系 (base_link)
            P_c = np.append(self.last_stem_3d_pos, 1.0)
            P_b = T_b_c @ P_c
            
            # 2. 在車體系下，扣除這段時間內車體產生的相對運動量 (逆運動學預測)
            dx = vx * dt
            dy = vy * dt
            dtheta = wz * dt

            P_b[0] -= dx
            P_b[1] -= dy

            cos_t = np.cos(-dtheta)
            sin_t = np.sin(-dtheta)
            nx = P_b[0] * cos_t - P_b[1] * sin_t
            ny = P_b[0] * sin_t + P_b[1] * cos_t
            P_b[0] = nx
            P_b[1] = ny

            # 3. 透過逆矩陣，將預測完的新車體座標，重新投影回當前的相記光學系
            T_c_b = np.linalg.inv(T_b_c)
            P_c_new = T_c_b @ P_b
            
            return P_c_new[:3]

        except Exception as e:
            rospy.logwarn_throttle(2.0, f"[Kinematics TF] Lookup failed, fallback to static: {e}")
            return self.last_stem_3d_pos


    def __init__(self):
        self.bridge = CvBridge()
        self.data_lock = threading.RLock()
        self.pending_detection = None
        self.pending_harvest = False
        self.rgb_packet = self.depth_packet = None
        self.K = None
        self.current_twist = Twist()
        self.init_parameter()
        self.tf_broadcaster = tf.TransformBroadcaster()
        self.tf_listener = tf.TransformListener()
        self.detector, self.det_device = self.load_detector(self.det_model)
        dummy = np.zeros((self.det_imgsz, self.det_imgsz, 3), np.uint8)
        self.detector.predict(source=dummy, imgsz=self.det_imgsz,
                              conf=self.monitor_conf, device=self.det_device, verbose=False)
        self.prompt_models = {}
        for mode in sorted({self.bunch_pipeline_mode,
                            2 if self.stem_pipeline_mode == 4 else self.stem_pipeline_mode}):
            if mode == 4:
                continue
            ckpt = {1: self.sam_ckpt, 2: self.sam2_ckpt, 3: self.fastsam_ckpt}[mode]
            self.prompt_models[mode] = FastSAM(ckpt) if mode == 3 else SAM(ckpt)
        self.seg_detector = (YOLO(self.seg_model, task='segment')
                             if self.bunch_pipeline_mode == 4 else None)
        self.sam2_tracker = None
        if self.stem_pipeline_mode == 4:
            from ultralytics.models.sam import SAM2DynamicInteractivePredictor
            self.sam2_tracker = SAM2DynamicInteractivePredictor(overrides=dict(
                conf=0.01, task='segment', mode='predict', imgsz=1024,
                model=self.sam2_ckpt, save=False), max_obj_num=3)
        # 延用既有 Cutie API；路徑可由 launch 指定。
        if self.cutie_path and self.cutie_path not in sys.path:
            sys.path.insert(0, self.cutie_path)
        from cutie.inference.inference_core import InferenceCore
        from cutie.utils.get_default_model import get_default_model
        if not torch.cuda.is_available():
            raise RuntimeError('此版本沿用原版 CUDA Cutie，需可用的 NVIDIA CUDA 環境。')
        self.InferenceCore = InferenceCore
        self.cutie_net = get_default_model().eval().cuda()
        self.cutie_processor = None
        self.color = self.depth_m = self.depth_vis = None
        self.bunch_name, self.stem_name = self.fruit_name, self.frond_name
        self._rgb_win_created = self._depth_win_created = False
        self._rgb_win_sized = self._depth_win_sized = False
        self._rgb_initial_size = self._depth_initial_size = (900, 720)
        self._last_stamp = None
        self._last_active_wall = None
        self.allowed = self.yolo_start_mode == 'immediate'
        self.det_select_mode_current = self.det_select_mode
        self.reset_session('startup')
        self.conf_pub = rospy.Publisher(self.state_topic, Confidence, queue_size=1, latch=True)
        self.image_sub = rospy.Subscriber(self.image_topic, Image, self.imageCallback, queue_size=1)
        self.depth_sub = rospy.Subscriber(self.depth_topic, Image, self.depthCallback, queue_size=1)
        self.info_sub = rospy.Subscriber(self.info_topic, CameraInfo, self.infoCallback, queue_size=1)
        self.ready_sub = rospy.Subscriber(self.state_topic + '_detection', Detection,
                                          self.detectionCallback, queue_size=1)
        self.cmd_sub = rospy.Subscriber(self.cmd_vel_topic, Twist, self.cmd_vel_callback, queue_size=1)
        self.done_sub = rospy.Subscriber(self.state_topic + '_harvest_done', Bool,
                                         self.harvestDoneCallback, queue_size=1)
        self.window_create()
        rospy.logwarn('[RGBD CUTIE] 獨立新版；不可同時啟動舊 tracker（共用 TF 與 FFB_state）。')

    def init_parameter(self):
        gp = lambda key, default: rospy.get_param('~' + key, default)
        self.image_topic = gp('image_topic', '/camera/color/image_raw')
        self.info_topic = gp('info_topic', '/camera/color/camera_info')
        self.depth_topic = gp('depth_topic', '/camera/aligned_depth_to_color/image_raw')
        self.camera_tf = gp('camera_tf', 'camera_color_optical_frame')
        self.fruit_name = gp('fruit_name', 'oilpalm')
        self.frond_name = gp('frond_name', 'frond')
        self.state_topic = gp('state_topic', '/FFB_state')
        self.cmd_vel_topic = gp('postproc/frond/cmd_vel_topic', '/cmd_vel')
        self.det_model = gp('det_model', '')
        self.seg_model = gp('postproc/seg_model', '')
        self.sam_ckpt = gp('postproc/sam_ckpt', '')
        self.sam2_ckpt = gp('postproc/sam2_ckpt', '')
        self.fastsam_ckpt = gp('postproc/fastsam_ckpt', '')
        self.cutie_path = os.path.expanduser(gp('cutie_path', '/home/user/Cutie'))
        self.bunch_pipeline_mode = int(gp('postproc/fruit/pipeline_mode', 2))
        self.stem_pipeline_mode = int(gp('postproc/frond/pipeline_mode', 2))
        if self.bunch_pipeline_mode not in (1, 2, 3, 4) or self.stem_pipeline_mode not in (1, 2, 3, 4):
            raise ValueError('pipeline_mode 必須為 1~4')
        self.det_conf = float(gp('det_conf', 0.25))
        self.monitor_conf = float(gp('policy/monitor_det_conf', 0.10))
        self.det_imgsz = int(gp('det_imgsz', 640))
        self.seg_imgsz = self.det_imgsz
        self.roi_expand = float(gp('roi_expand', 0.01))
        self.det_select_mode = gp('det_select_mode', 'nearest_depth')
        if self.det_select_mode not in ('nearest_depth', 'score', 'middle'):
            raise ValueError('det_select_mode 必須為 nearest_depth / score / middle')
        self.yolo_start_mode = gp('yolo_start_mode', 'wait')
        self.cls_bunch = int(gp('classes/fruit', 0))
        self.cls_stem = int(gp('classes/frond', 1))
        self.middle_depth_tie_px = float(gp('selection/middle_depth_tie_px', 40.0))
        self.init_det_patience = max(1, int(gp('init_det_patience', 15)))
        self.confirm_frames = max(2, int(gp('tracking/confirm_frames', 3)))
        self.assoc_iou = float(gp('tracking/association_iou', 0.20))
        self.max_area_ratio = float(gp('tracking/max_area_ratio', 2.0))
        self.max_jump_m = float(gp('tracking/max_jump_m', 0.06))
        self.ema_alpha = float(gp('tracking/ema_alpha', 0.6))
        self.stem_depth_min = float(gp('depth/min_m', 0.1))
        self.stem_depth_max = float(gp('depth/max_m', 3.0))
        self.min_depth_fraction = float(gp('depth/min_valid_fraction', 0.5))
        self.bottom_k = max(5, int(gp('depth/bottom_k', 20)))
        self.root_band_px = max(1, int(gp('depth/root_band_px', 8)))
        self.max_depth_spread = float(gp('depth/max_root_spread_m', 0.04))
        self.yolo_every = max(1, int(gp('policy/yolo_every_n_frames', 5)))
        self.near_distance = float(gp('policy/near_depth_m', 0.65))
        self.low_score = float(gp('policy/low_score', 0.55))
        self.high_patience = max(1, int(gp('policy/high_patience', 3)))
        self.foreground_gap = float(gp('policy/min_front_gap_m', 0.02))
        self.min_overlap_pixels = max(1, int(gp('policy/min_overlap_pixels', 30)))
        self.min_front_fraction = float(gp('policy/min_front_fraction', 0.5))
        self.leaf_confirm = max(2, int(gp('policy/frond_confirm_checks', 3)))
        self.score_timeout = float(gp('tracking/score_timeout_sec', 2.0))
        self.sensor_timeout = float(gp('tracking/sensor_timeout_sec', 0.6))
        self.max_pair_dt = float(gp('tracking/max_rgb_depth_dt_sec', 0.15))
        self.max_process_sec = float(gp('tracking/max_process_sec', 2.0))
        self.resume_gap = float(gp('tracking/resume_gap_sec', 0.6))
        self.internal_size = int(gp('tracking/cutie_max_internal_size', 640))
        self.show_rgb_win = bool(gp('show_rgb_window', True))
        self.show_depth_win = bool(gp('show_depth_window', False))
        self.rgb_win_name = gp('rgb_win_name', 'RGB-Cutie')
        self.depth_win_name = gp('depth_win_name', 'Depth-Cutie')
        self.rgb_win_xy = gp('rgb_window_xy', [100, 500])
        self.depth_win_xy = gp('depth_window_xy', [100, 100])
        self.max_depth_mm = float(gp('max_depth_mm', 2000.0))
        self.colormap_id = int(gp('colormap', 2))
        self.invert_colormap = bool(gp('invert_colormap', False))
        if not 0 < self.monitor_conf <= self.det_conf <= 1:
            raise ValueError('需 0 < monitor_det_conf <= det_conf <= 1')
        if not self.monitor_conf < self.low_score <= 1:
            raise ValueError('low_score 必須大於 monitor_det_conf，否則低分候選會先被 YOLO 濾掉')
        if not (0 < self.ema_alpha <= 1 and self.stem_depth_min < self.stem_depth_max):
            raise ValueError('深度或 EMA 參數不合法')

    def reset_session(self, reason):
        self.mode = 'fruit'
        self.locked = False
        self.manual_hold = False
        self.hold_seen_disabled = False
        self.lock_reference_valid = False
        self.active_mask = self.active_bbox = self.pose = None
        self.previous_good_mask = self.previous_good_pose = None
        self.last_stem_3d_pos = self.last_stem_time = None
        self.candidate_bbox = self.candidate_depth = None
        self.candidate_count = 0
        self.good_count = 0
        self.frame_count = 0
        self.det_score = None
        self.score_wall = None
        self.low_count = 0
        self.leaf_bbox = None
        self.leaf_count = 0
        self.last_detections = None
        self.status = 'SEARCH: ' + reason
        self.reset_trackers()
        rospy.loginfo('[RESET] %s', reason)

    def reset_trackers(self):
        if self.cutie_processor is not None:
            self.cutie_processor.clear_memory()
        self.cutie_processor = self.InferenceCore(self.cutie_net, cfg=self.cutie_net.cfg)
        self.cutie_processor.max_internal_size = self.internal_size
        if self.sam2_tracker is not None:
            self.sam2_tracker.reset_memory()

    def imageCallback(self, msg):
        try:
            im = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self.data_lock:
                self.rgb_packet = (im, msg.header.stamp.to_sec(), time.monotonic(), msg.header.frame_id)
        except Exception as exc:
            rospy.logwarn_throttle(1.0, '[RGB] %s', exc)

    def depthCallback(self, msg):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, 'passthrough').astype(np.float32)
            enc = msg.encoding.upper()
            if enc in ('16UC1', 'TYPE_16UC1'):
                d *= 0.001
            elif enc not in ('32FC1', 'TYPE_32FC1'):
                raise ValueError('不支援的深度 encoding: ' + msg.encoding)
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            with self.data_lock:
                self.depth_packet = (d, msg.header.stamp.to_sec(), time.monotonic())
        except Exception as exc:
            rospy.logwarn_throttle(1.0, '[DEPTH] %s', exc)

    def infoCallback(self, msg):
        if msg.K[0] > 0 and msg.K[4] > 0:
            with self.data_lock:
                self.K = np.asarray(msg.K, dtype=np.float64).reshape(3, 3)

    def detectionCallback(self, msg):
        # 所有模式與記憶體修改都在主迴圈做，避免 ROS callback 與 GPU 推論互相重置。
        with self.data_lock:
            self.pending_detection = (bool(msg.detection_allowed),
                                      str(msg.det_select_mode).strip().lower())

    def harvestDoneCallback(self, msg):
        if msg.data:
            with self.data_lock:
                self.pending_harvest = True

    def handle_commands(self):
        with self.data_lock:
            done, command = self.pending_harvest, self.pending_detection
            self.pending_harvest = False
            self.pending_detection = None
        if done:
            self.reset_session('harvest done')
            self.allowed = self.yolo_start_mode == 'immediate'
            command = None  # 舊的 middle 命令不得在完成後重新鎖定。
        if command is None:
            return
        allowed, mode = command
        if mode not in ('score', 'nearest_depth', 'middle'):
            mode = 'score'
        old_allowed, old_mode = self.allowed, self.det_select_mode_current
        self.allowed = allowed
        self.det_select_mode_current = mode
        if self.manual_hold:
            if not allowed:
                self.hold_seen_disabled = True
            if allowed and mode in ('nearest_depth', 'score') and (
                    self.hold_seen_disabled or old_mode == 'middle'):
                self.reset_session('PBVS explicit search restart')
            return
        if allowed and mode == 'middle' and not self.locked:
            self.lock_reference_valid = self.output_ready()
            self.locked = True
            self.status = 'LOCKED' if self.lock_reference_valid else 'LOCK WAIT: no verified target'
            if not self.lock_reference_valid:
                self.pose = None
            rospy.logwarn('[LOCK] mode=%s, verified=%s', self.mode, self.lock_reference_valid)
        elif allowed and mode in ('nearest_depth', 'score') and self.locked:
            self.reset_session('PBVS returned to search')
        if allowed and not old_allowed:
            # 長時間暫停（含原 PBVS 車體里程計接近階段）後，舊影像記憶不直接續用。
            if self._last_active_wall is not None and time.monotonic() - self._last_active_wall > self.resume_gap:
                if self.locked:
                    self.lock_reference_valid = False
                    self.status = 'LOCK WAIT: long pause; restart PBVS'
                else:
                    self.reset_session('resume after motion/pause')

    @staticmethod
    def bbox_iou(a, b):
        if a is None or b is None:
            return 0.0
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0., x2-x1) * max(0., y2-y1)
        aa = max(0., a[2]-a[0]) * max(0., a[3]-a[1])
        ab = max(0., b[2]-b[0]) * max(0., b[3]-b[1])
        return inter / max(aa + ab - inter, 1e-6)

    @staticmethod
    def mask_bbox(mask):
        yy, xx = np.where(mask)
        if len(xx) == 0:
            return None
        return np.array([xx.min(), yy.min(), xx.max()+1, yy.max()+1], np.float32)

    def segment(self, bbox, mode, cls):
        mask = self.get_mask_by_mode(self.color, np.asarray(bbox), mode,
                                     target_cls=cls, allow_bbox_fallback=False)
        if mask is None or mask.shape != self.depth_m.shape:
            return None
        # bbox prompt 不是硬邊界；不允許外洩到框外另一個物件。
        x1, y1, x2, y2 = self.clip_xyxy(bbox, self.color.shape[1], self.color.shape[0]).astype(int)
        roi = np.zeros(mask.shape, dtype=bool)
        roi[y1:y2, x1:x2] = True
        mask = mask.astype(bool) & roi
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        if n <= 1:
            return None
        mask = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        return mask if int(mask.sum()) >= 50 else None

    def root_pose(self, mask):
        """底部薄帶必須有有效深度；不沿遮罩向上退到另一個切割高度。"""
        yy, xx = np.where(mask)
        if len(xx) < 50:
            return None, None, 'mask too small'
        bottom = int(yy.max())
        band = yy >= bottom - self.root_band_px
        by, bx = yy[band], xx[band]
        zz = self.depth_m[by, bx]
        valid = np.isfinite(zz) & (zz > self.stem_depth_min) & (zz < self.stem_depth_max)
        if valid.sum() < 10 or valid.mean() < self.min_depth_fraction:
            return None, None, 'bottom depth invalid'
        by, bx, zz = by[valid], bx[valid], zz[valid]
        inds = np.argsort(by)[-self.bottom_k:]
        by, bx, zz = by[inds], bx[inds], zz[inds]
        if np.percentile(zz, 90) - np.percentile(zz, 10) > self.max_depth_spread:
            return None, None, 'bottom depth inconsistent'
        # 選真實存在於遮罩內的底部 pixel；深度用該小群中位數降低量測雜訊。
        j = int(np.argmin((bx-np.median(bx))**2 + (by-np.median(by))**2))
        u, v, z = int(bx[j]), int(by[j]), float(np.median(zz))
        p = self._backproject_uvz(u, v, z)
        # 保留幾何姿態介面：+Y 從底部指向上方遮罩中心；非模型 6D 姿態。
        upper = yy <= np.percentile(yy, 20)
        uz = self.depth_m[yy[upper], xx[upper]]
        uv = np.isfinite(uz) & (uz > self.stem_depth_min) & (uz < self.stem_depth_max)
        y_axis = np.array([0., -1., 0.])
        if uv.sum() >= 10:
            top = self._backproject_uvz(np.median(xx[upper][uv]),
                                        np.median(yy[upper][uv]), np.median(uz[uv]))
            y_axis = self._normalize_vec(top-p, y_axis)
        ray = self._normalize_vec(p, [0., 0., 1.])
        z_axis = ray - np.dot(ray, y_axis) * y_axis
        if np.linalg.norm(z_axis) < 1e-6:
            base = np.eye(3)[int(np.argmin(np.abs(y_axis)))]
            z_axis = base - np.dot(base, y_axis)*y_axis
        z_axis = self._normalize_vec(z_axis, [0., 0., 1.])
        x_axis = self._normalize_vec(np.cross(y_axis, z_axis), [1., 0., 0.])
        z_axis = np.cross(x_axis, y_axis)
        T = np.eye(4)
        T[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
        T[:3, 3] = p
        return T, (u, v), 'OK'

    def init_tracker(self, mask):
        self.reset_trackers()
        if self.mode == 'frond' and self.stem_pipeline_mode == 4:
            bbox = self.mask_bbox(mask).astype(int).tolist()
            result = self.sam2_tracker(source=self.color, bboxes=[bbox], obj_ids=[2], update_memory=True)
            return self.sam_result_mask(result)
        return self.cutie_step(mask)

    def sam_result_mask(self, result):
        if not result or result[0].masks is None:
            return None
        m = result[0].masks.data.detach().cpu().numpy()
        if m.size == 0:
            return None
        m = m[0] if m.ndim == 3 else m
        if m.shape != self.depth_m.shape:
            m = cv2.resize(m.astype(np.uint8), (self.color.shape[1], self.color.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        return m > 0

    def cutie_step(self, mask=None):
        label = 1 if self.mode == 'fruit' else 2
        img = F.to_tensor(cv2.cvtColor(self.color, cv2.COLOR_BGR2RGB)).cuda().float()
        with torch.inference_mode(), torch.cuda.amp.autocast():
            if mask is not None:
                init = torch.from_numpy(mask.astype(np.int64)*label).cuda().long()
                prob = self.cutie_processor.step(img, init, objects=[label])
            else:
                prob = self.cutie_processor.step(img)
            out = self.cutie_processor.output_prob_to_mask(prob)
        m = out.squeeze().detach().cpu().numpy() == label
        return m if m.shape == self.depth_m.shape else None

    def match_detection(self, dets, bbox, cls):
        boxes, scores, classes, _ = dets
        indices = np.where(classes == cls)[0]
        if bbox is None or not len(indices):
            return None
        ranked = sorted(((self.bbox_iou(bbox, boxes[i]), int(i)) for i in indices), reverse=True)
        if ranked[0][0] < self.assoc_iou:
            return None
        # 相鄰同類框與目前目標同樣吻合時，視為身分不明。
        if len(ranked) > 1 and ranked[1][0] >= self.assoc_iou and ranked[0][0]-ranked[1][0] < 0.10:
            return None
        return ranked[0][1]

    def accept_mask(self, mask):
        if mask is None:
            self.pose = None
            self.good_count = 0
            self.status = 'WAIT: tracker has no mask'
            return False
        T, pixel, reason = self.root_pose(mask)
        if T is None:
            self.pose = None
            self.good_count = 0
            self.status = 'WAIT: ' + reason
            return False
        if self.previous_good_mask is not None:
            area_ratio = mask.sum() / max(1, self.previous_good_mask.sum())
            bb = self.mask_bbox(mask)
            if not 1/self.max_area_ratio <= area_ratio <= self.max_area_ratio or self.bbox_iou(
                    bb, self.mask_bbox(self.previous_good_mask)) < self.assoc_iou:
                self.pose = None
                self.good_count = 0
                self.status = 'WAIT: mask area/position jump'
                return False
        if self.previous_good_pose is not None:
            predicted = self.get_predicted_stem_pos(rospy.Time.now())
            reference = self.previous_good_pose[:3, 3] if predicted is None else predicted
            if np.linalg.norm(T[:3, 3] - reference) > self.max_jump_m:
                self.pose = None
                self.good_count = 0
                self.status = 'WAIT: 3D cut point jump'
                return False
            T[:3, 3] = (self.ema_alpha*T[:3, 3] +
                          (1-self.ema_alpha)*reference)
        self.active_mask = mask
        self.active_bbox = self.mask_bbox(mask)
        self.pose = T
        self.root_pixel = pixel
        self.previous_good_mask = mask.copy()
        self.previous_good_pose = T.copy()
        self.last_stem_3d_pos = T[:3, 3].copy()
        self.last_stem_time = rospy.Time.now()
        self.good_count += 1
        self.status = 'TRACKING' if self.good_count >= self.confirm_frames else 'VERIFYING'
        return True

    def search(self):
        dets = self.yolo_det_all(self.detector, self.color, self.det_imgsz, self.monitor_conf)
        self.last_detections = dets
        boxes, scores, classes, _ = dets
        bbox, score = self.select_yolo_bbox(boxes, scores, classes, self.color.shape,
                                          self.cls_bunch, self.det_select_mode_current, self.det_conf)
        if bbox is None:
            self.candidate_count = 0
            self.candidate_bbox = None
            self.status = 'SEARCH: no fruit'
            return
        z = self._bbox_depth_median(bbox)
        consistent = (self.bbox_iou(bbox, self.candidate_bbox) >= self.assoc_iou and
                      z is not None and self.candidate_depth is not None and
                      abs(z-self.candidate_depth) <= self.max_jump_m)
        self.candidate_count = self.candidate_count+1 if consistent else 1
        self.candidate_bbox, self.candidate_depth = bbox.copy(), z
        self.status = 'VERIFY ROI %d/%d' % (self.candidate_count, self.init_det_patience)
        if z is None or self.candidate_count < self.init_det_patience:
            return
        mask = self.segment(bbox, self.bunch_pipeline_mode, self.cls_bunch)
        if mask is None:
            self.status = 'SEARCH: segmentation failed'
            return
        T, _, reason = self.root_pose(mask)
        if T is None:
            self.status = 'SEARCH: ' + reason
            return
        self.det_score = float(score)
        self.score_wall = time.monotonic()
        self.accept_mask(self.init_tracker(mask))

    def find_occluding_frond(self, dets):
        """無 CAD 的啟發式：果串 bbox 內的葉莖遮罩 + 比可見果面更近的深度。
        不能在同一 pixel 比對果串 mask：SAM 通常只保留可見果面，兩 mask 本來就不重疊。
        """
        if self.active_mask is None or self.active_bbox is None:
            return None
        depth = self.depth_m
        valid = np.isfinite(depth) & (depth > self.stem_depth_min) & (depth < self.stem_depth_max)
        fv = depth[self.active_mask & valid]
        if fv.size < 30:
            return None
        fruit_surface_z = float(np.median(fv))
        x1, y1, x2, y2 = self.active_bbox.astype(int)
        fruit_roi = np.zeros(depth.shape, dtype=bool)
        fruit_roi[y1:y2, x1:x2] = True
        boxes, scores, classes, _ = dets
        best = None
        for i in np.where((classes == self.cls_stem) & (scores >= self.det_conf))[0]:
            if self.bbox_iou(self.active_bbox, boxes[i]) <= 0:
                continue
            mode = 2 if self.stem_pipeline_mode == 4 else self.stem_pipeline_mode
            mask = self.segment(boxes[i], mode, self.cls_stem)
            if mask is None:
                continue
            overlap = mask & fruit_roi
            ov = overlap & valid
            n = int(ov.sum())
            if n < self.min_overlap_pixels or n/max(1, int(overlap.sum())) < self.min_depth_fraction:
                continue
            front = ov & (depth < fruit_surface_z-self.foreground_gap)
            frac = front.sum()/n
            if front.sum() < self.min_overlap_pixels or frac < self.min_front_fraction:
                continue
            T, _, _ = self.root_pose(mask)
            if T is None:
                continue
            rank = (int(front.sum()), float(frac), float(scores[i]))
            if best is None or rank > best[0]:
                best = (rank, boxes[i].copy(), mask, float(scores[i]))
        return best

    def monitor(self):
        dets = self.yolo_det_all(self.detector, self.color, self.det_imgsz, self.monitor_conf)
        self.last_detections = dets
        cls = self.cls_bunch if self.mode == 'fruit' else self.cls_stem
        idx = self.match_detection(dets, self.active_bbox, cls)
        self.det_score = None if idx is None else float(dets[1][idx])
        self.score_wall = time.monotonic()
        if idx is None:
            self.low_count = 0
            self.leaf_count = 0
            self.leaf_bbox = None
            self.status = 'WAIT: YOLO identity unconfirmed'
            return
        if self.locked or self.mode != 'fruit' or self.pose is None:
            return
        z = float(self.pose[2, 3])
        if z > self.near_distance or self.det_score >= self.low_score:
            self.low_count = self.leaf_count = 0
            self.leaf_bbox = None
            return
        self.low_count += 1
        self.status = 'OCCLUSION CHECK %d/%d' % (self.low_count, self.high_patience)
        if self.low_count < self.high_patience:
            return
        leaf = self.find_occluding_frond(dets)
        if leaf is None:
            self.leaf_count = 0
            self.leaf_bbox = None
            self.status = 'WAIT: low fruit score, no verified frond'
            return
        _, bbox, mask, score = leaf
        self.leaf_count = self.leaf_count+1 if self.bbox_iou(bbox, self.leaf_bbox) >= self.assoc_iou else 1
        self.leaf_bbox = bbox
        self.status = 'VERIFY OCCLUDING FROND %d/%d' % (self.leaf_count, self.leaf_confirm)
        if self.leaf_count < self.leaf_confirm:
            return
        self.mode = 'frond'
        self.last_stem_3d_pos = self.last_stem_time = None
        self.pose = self.previous_good_pose = self.previous_good_mask = None
        self.good_count = 0
        self.det_score = score
        self.score_wall = time.monotonic()
        self.low_count = 0
        self.accept_mask(self.init_tracker(mask))
        rospy.logwarn('[MODE] fruit -> frond: low YOLO score + repeated foreground frond evidence')

    def output_ready(self):
        if self.manual_hold or self.pose is None or self.good_count < self.confirm_frames:
            return False
        if self.locked and not self.lock_reference_valid:
            return False
        if self.det_score is None or self.score_wall is None:
            return False
        if time.monotonic()-self.score_wall > self.score_timeout:
            return False
        # 近距離低分判斷尚未完成，先不讓 PBVS 進入 middle 鎖定。
        if not self.locked and self.mode == 'fruit' and self.pose[2, 3] <= self.near_distance:
            if self.det_score < self.low_score:
                return False
        return True

    def publish_result(self, ready=False, state=None):
        msg = Confidence()
        msg.stamp = rospy.Time.now()
        msg.frame_id = self.fruit_name if self.mode == 'fruit' else self.frond_name
        msg.state = self.mode + ':' + (state or ('STABLE' if ready else 'WAITING'))
        msg.object_detection = bool(ready)
        # 沿用欄位；意義明確定為「最近一次配對 YOLO 分數」，不是 Cutie 分數或遮蔽率。
        msg.object_IoU = float(self.det_score) if ready and self.det_score is not None else 0.0
        if ready:
            p = self.pose[:3, 3]
            q = tf.transformations.quaternion_from_matrix(self.pose)
            msg.position = Point(*map(float, p))
            msg.orientation = Quaternion(*map(float, q))
            self.broadcast_transform_and_pose(self.pose, self.mode, self.camera_tf)
        else:
            msg.position = Point(0., 0., 0.)
            msg.orientation = Quaternion(0., 0., 0., 1.)
        self.conf_pub.publish(msg)

    def pump_windows(self, rgb_frame=None, depth_frame=None):
        self.window_create()
        if self.show_rgb_win and rgb_frame is not None:
            cv2.imshow(self.rgb_win_name, rgb_frame)
        if self.show_depth_win and depth_frame is not None:
            cv2.imshow(self.depth_win_name, depth_frame)
        if not (self.show_rgb_win or self.show_depth_win):
            return
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            rospy.signal_shutdown('user quit')
        elif key == ord('d'):
            self.show_depth_win = not self.show_depth_win
            if not self.show_depth_win and self._depth_win_created:
                cv2.destroyWindow(self.depth_win_name)
                self._depth_win_created = False
        elif key == ord('t'):
            self.manual_hold = True
            self.hold_seen_disabled = False
            self.pose = None
            self.good_count = 0
            self.active_mask = self.active_bbox = None
            self.reset_trackers()
            self.status = 'T HOLD: restart PBVS task to search again'
            self.publish_result(False)
            rospy.logwarn('[T HOLD] 僅中止視覺追蹤，不是急停；不會停止 PBVS 的開鋸/盲伸階段。')

    def draw(self):
        vis = None if self.color is None else self.color.copy()
        if vis is not None:
            if self.last_detections is not None:
                b, s, c, _ = self.last_detections
                vis = self.draw_yolo_detections(vis, b, s, c, selected_xyxy=self.active_bbox)
            if self.active_mask is not None:
                vis = self._overlay_mask(vis, self.active_mask, alpha=0.35,
                                          color=(0, 255, 255) if self.mode == 'frond' else (0, 160, 0))
            if self.pose is not None:
                cv2.circle(vis, self.root_pixel, 6, (0, 0, 255), -1)
            score = '--' if self.det_score is None else '%.2f' % self.det_score
            cv2.putText(vis, '%s %s YOLO=%s' % (self.mode.upper(), 'LOCKED' if self.locked else 'SEARCH/TRACK', score),
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            cv2.putText(vis, self.status, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 255), 2)
            if self.pose is not None:
                xyz = self.pose[:3, 3]
                cv2.putText(vis, 'Z=%.3fm  range=%.3fm  valid=%s' % (
                    xyz[2], np.linalg.norm(xyz), self.output_ready()), (10, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.putText(vis, 't: hold vision (NOT emergency stop)  q: quit  d: depth',
                        (10, vis.shape[0]-12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        self.pump_windows(vis, self.depth_vis)

    def snapshot(self):
        with self.data_lock:
            if self.rgb_packet is None or self.depth_packet is None or self.K is None:
                return None
            rgb, rs, rw, frame = self.rgb_packet
            depth, ds, dw = self.depth_packet
            K = self.K.copy()
        now = time.monotonic()
        if max(now-rw, now-dw) > self.sensor_timeout:
            return None
        if rgb.shape[:2] != depth.shape:
            return None
        if frame and frame != self.camera_tf:
            rospy.logwarn_throttle(2.0, '[RGB] frame_id 與 camera_tf 不同；等待正確座標系')
            return None
        # 有 ROS timestamp 時以 sensor timestamp 配對；否則以到達時間檢查。
        if abs((rs-ds) if rs > 0 and ds > 0 else (rw-dw)) > self.max_pair_dt:
            return None
        token = (rs, rw)
        return rgb.copy(), depth.copy(), K, token

    def spin(self):
        rate = rospy.Rate(30)
        try:
            while not rospy.is_shutdown():
                self.handle_commands()
                ready = False
                packet = self.snapshot()
                if not self.allowed:
                    self.status = 'PAUSED by PBVS'
                    self.publish_result(False, 'PAUSED')
                elif self.manual_hold:
                    self.status = 'T HOLD: restart PBVS task'
                    self.publish_result(False)
                elif packet is None:
                    self.status = 'WAIT: RGB/depth stale, unsynced or unavailable'
                    self.good_count = 0
                    self.publish_result(False)
                elif packet[3] == self._last_stamp:
                    # 無新影像時不重複累積穩定幀；超時由 snapshot 分支發布 invalid。
                    pass
                else:
                    self.color, self.depth_m, self.K, self._last_stamp = packet
                    depth8 = np.uint8(np.clip(self.depth_m*1000/self.max_depth_mm, 0, 1)*255)
                    if self.invert_colormap:
                        depth8 = 255-depth8
                    self.depth_vis = cv2.applyColorMap(depth8, self.colormap_id)
                    started = time.monotonic()
                    try:
                        self.frame_count += 1
                        if self.locked and not self.lock_reference_valid:
                            self.status = 'LOCK WAIT: restart PBVS task'
                        elif self.active_mask is None:
                            self.search()
                        else:
                            mask = (self.sam_result_mask(self.sam2_tracker(source=self.color))
                                    if self.mode == 'frond' and self.stem_pipeline_mode == 4
                                    else self.cutie_step())
                            self.accept_mask(mask)
                            if self.frame_count % self.yolo_every == 0:
                                self.monitor()
                            if (not self.locked and self.good_count == 0 and
                                    self.mode == 'fruit'):
                                self.reset_session('unlocked tracking failure')
                        ready = self.output_ready()
                    except Exception as exc:
                        rospy.logerr_throttle(1.0, '[RGBD CUTIE] %s', exc)
                        self.pose = None
                        self.good_count = 0
                        self.status = 'WAIT: processing exception (see ROS log)'
                    # 太慢的計算結果不當成當前可控制量。
                    if time.monotonic()-started > self.max_process_sec:
                        ready = False
                        self.good_count = 0
                        self.status = 'WAIT: processing latency exceeded'
                    self._last_active_wall = time.monotonic()
                    # 推論期間若收到停止、middle 或完成事件，先處理，不能再發布一筆過時 STABLE。
                    self.handle_commands()
                    ready = ready and self.allowed and self.output_ready()
                    self.publish_result(ready)
                self.draw()
                rate.sleep()
        finally:
            self.publish_result(False, 'PAUSED')
            cv2.destroyAllWindows()


if __name__ == '__main__':
    rospy.init_node('pipeline_tracker', anonymous=False)
    RGBDCutiePipelineTracker().spin()
