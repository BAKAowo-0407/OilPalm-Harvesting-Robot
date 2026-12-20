#!/home/user/anaconda3/envs/foundationpose/bin/python3
# -*- coding: utf-8 -*-
"""RGB-D Cutie V2.6 (DEMO 穩定精簡版 + 效能監控)
核心改進：
1. 固定 SAM2 + Cutie 管線，移除未使用的模型與死碼。
2. 單一狀態機：SEARCH_FRUIT -> TRACK_FRUIT -> TRACK_FROND。
3. 果串初始化後「立即判斷遮蔽」，確認無遮擋才允許輸出果串座標移動；若確認有前景葉莖則切換為 TRACK_FROND。
4. 葉莖遮蔽檢查先用 YOLO 框 + 深度快篩，每輪最多只對「最靠前的 1 根葉莖」跑 SAM2，避免同步推論超時。
5. 加入單幀雜訊容錯緩衝 (max_miss_frames)，不因 1 幀深度破洞或跳動就清空追蹤與確認狀態。
6. GUI 主畫面文字改用 Pillow 渲染粗體 Times New Roman（自動相容 Liberation Serif Bold）。
7. 終端機 log 同步顯示 Cutie 單幀推論耗時 (ms) 與整體 FPS，方便與 V2.5 對比。
"""
import os
import sys
import math
import time
import threading
from collections import deque
import numpy as np
import cv2
import torch
import rospy
import tf
import torchvision.transforms.functional as F
from PIL import Image as PILImage, ImageDraw, ImageFont
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point, Quaternion, Twist
from std_msgs.msg import Bool, String
from cv_bridge import CvBridge
from forklift_msg.msg import Confidence, Detection
from ultralytics import YOLO, SAM



class RGBDCutiePipelineTrackerV24:
    def __init__(self):
        self.bridge = CvBridge()
        self.data_lock = threading.RLock()
        self.pending_detection = None
        self.pending_harvest = False
        self.rgb_packet = None
        self.depth_packet = None
        self._rgb_recent = deque(maxlen=6)
        self._depth_recent = deque(maxlen=6)
        self._last_rgb_used = 0.0
        self._last_depth_used = 0.0
        self.K = None
        self.current_twist = Twist()

        self.init_parameter()

        # 尋找粗體 Times New Roman 字體（若未安裝微軟字型，自動退回等寬相容的 Liberation Serif Bold）
        self._font_path = self._find_tnr_bold_font()
        self._font_cache = {}
        if self._font_path:
            rospy.loginfo('[V24 FONT] 使用粗體襯線字型: %s', self._font_path)
        else:
            rospy.logwarn('[V24 FONT] 找不到 Times New Roman Bold 字型，將退回 OpenCV 預設字體。')

        self.tf_broadcaster = tf.TransformBroadcaster()
        self.tf_listener = tf.TransformListener()

        # 載入 YOLO 偵測器並預熱
        self.detector, self.det_device = self.load_detector(self.det_model)
        dummy = np.zeros((self.det_imgsz, self.det_imgsz, 3), np.uint8)
        self.detector.predict(source=dummy, imgsz=self.det_imgsz,
                              conf=self.monitor_conf, device=self.det_device, verbose=False)

        # 載入 SAM2
        self.sam2_model = SAM(self.sam2_ckpt)

        # 載入 Cutie
        if self.cutie_path and self.cutie_path not in sys.path:
            sys.path.insert(0, self.cutie_path)
        from cutie.inference.inference_core import InferenceCore
        from cutie.utils.get_default_model import get_default_model
        if not torch.cuda.is_available():
            raise RuntimeError('V2.4 需要可用的 NVIDIA CUDA 環境來執行 Cutie。')
        self.InferenceCore = InferenceCore
        self.cutie_net = get_default_model().eval().cuda()
        self.cutie_processor = None

        # 影像與 GUI 狀態
        self.color = None
        self.depth_m = None
        self.depth_vis = None
        self._rgb_win_created = False
        self._depth_win_created = False
        self._rgb_initial_size = (900, 720)
        self._depth_initial_size = (900, 720)
        self._last_stamp = None
        self._last_active_wall = None

        # 效能監控（與 V2.5 同基準）
        self._cutie_ms_ema = 0.0
        self._loop_fps_ema = 0.0
        self._last_proc_wall = None

        self.allowed = (self.yolo_start_mode == 'immediate')
        self.det_select_mode_current = self.det_select_mode

        # GUI 專用狀態（不影響控制邏輯）
        self._display_phase = 'idle'
        self._display_kind = None
        self._display_last_depth = None
        self._display_frozen_depth = None
        self._display_pending_key = None

        self.reset_session('startup')

        # ROS 通訊介面（與 V2.3 完全一致）
        self.conf_pub = rospy.Publisher(self.state_topic, Confidence, queue_size=1, latch=True)
        self.close_raw_pub = rospy.Publisher(self.state_topic + "_close_raw", Confidence, queue_size=1)
        self.image_sub = rospy.Subscriber(self.image_topic, Image, self.imageCallback, queue_size=1, buff_size=2**24, tcp_nodelay=True)
        self.depth_sub = rospy.Subscriber(self.depth_topic, Image, self.depthCallback, queue_size=1, buff_size=2**24, tcp_nodelay=True)
        self.info_sub = rospy.Subscriber(self.info_topic, CameraInfo, self.infoCallback, queue_size=1)
        self.ready_sub = rospy.Subscriber(self.state_topic + '_detection', Detection,
                                          self.detectionCallback, queue_size=1)
        self.cmd_sub = rospy.Subscriber(self.cmd_vel_topic, Twist, self.cmd_vel_callback, queue_size=1)
        self.done_sub = rospy.Subscriber(self.state_topic + '_harvest_done', Bool,
                                         self.harvestDoneCallback, queue_size=1)
        self.display_stage_sub = rospy.Subscriber(
            self.display_stage_topic, String, self.display_stage_callback, queue_size=10)

        self.window_create()
        rospy.logwarn('[RGBD CUTIE V2.4] 已啟動（固定 SAM2+Cutie；先確認無遮擋才移動）。')

    @staticmethod
    def _find_tnr_bold_font():
        candidates = [
            '/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman_Bold.ttf',
            '/usr/share/fonts/truetype/msttcorefonts/timesbd.ttf',
            '/usr/local/share/fonts/Times_New_Roman_Bold.ttf',
            '/usr/local/share/fonts/timesbd.ttf',
            os.path.expanduser('~/.local/share/fonts/Times_New_Roman_Bold.ttf'),
            os.path.expanduser('~/.local/share/fonts/timesbd.ttf'),
            # Ubuntu 內建與 Times New Roman 完全等寬相容的粗體襯線字型
            '/usr/share/fonts/truetype/liberation/LiberationSerif-Bold.ttf',
            '/usr/share/fonts/truetype/liberation2/LiberationSerif-Bold.ttf',
            '/usr/share/fonts/truetype/freefont/FreeSerifBold.ttf',
            '/usr/share/fonts/truetype/dejavu/DejaVuSerif-Bold.ttf',
        ]
        for p in candidates:
            if os.path.isfile(p):
                return p
        return None

    def _get_pil_font(self, size):
        size = max(12, int(size))
        if size not in self._font_cache:
            self._font_cache[size] = ImageFont.truetype(self._font_path, size)
        return self._font_cache[size]

    def init_parameter(self):
        gp = lambda key, default: rospy.get_param('~' + key, default)
        self.image_topic = gp('image_topic', '/camera/color/image_raw')
        self.info_topic = gp('info_topic', '/camera/color/camera_info')
        self.depth_topic = gp('depth_topic', '/camera/aligned_depth_to_color/image_raw')
        self.camera_tf = gp('camera_tf', 'camera_color_optical_frame')
        self.fruit_name = gp('fruit_name', 'oilpalm')
        self.frond_name = gp('frond_name', 'frond')
        self.state_topic = gp('state_topic', '/FFB_state')
        self.display_stage_topic = gp('display/stage_topic', self.state_topic + '_display_stage')
        self.cmd_vel_topic = gp('postproc/frond/cmd_vel_topic', '/cmd_vel')

        self.det_model = gp('det_model', '')
        self.sam2_ckpt = gp('postproc/sam2_ckpt', '')
        self.cutie_path = os.path.expanduser(gp('cutie_path', '/home/user/Cutie'))

        self.yolo_start_mode = gp('yolo_start_mode', 'wait')
        self.det_conf = float(gp('det_conf', 0.25))
        self.monitor_conf = float(gp('policy/monitor_det_conf', 0.15))
        self.det_imgsz = int(gp('det_imgsz', 640))
        self.det_select_mode = gp('det_select_mode', 'nearest_depth')
        self.cls_fruit = int(gp('classes/fruit', 0))
        self.cls_frond = int(gp('classes/frond', 1))
        self.init_det_patience = max(1, int(gp('init_det_patience', 10)))
        self.middle_depth_tie_px = float(gp('selection/middle_depth_tie_px', 40.0))

        self.confirm_frames = max(1, int(gp('tracking/confirm_frames', 3)))
        self.max_miss_frames = max(1, int(gp('tracking/max_miss_frames', 4)))
        self.assoc_iou = float(gp('tracking/association_iou', 0.20))
        self.max_area_ratio = float(gp('tracking/max_area_ratio', 2.2))
        self.max_jump_m = float(gp('tracking/max_jump_m', 0.08))
        self.ema_alpha = float(gp('tracking/ema_alpha', 0.55))
        self.sensor_timeout = float(gp('tracking/sensor_timeout_sec', 0.6))
        self.max_pair_dt = float(gp('tracking/max_rgb_depth_dt_sec', 0.15))
        self.max_process_sec = float(gp('tracking/max_process_sec', 2.0))
        self.resume_gap = float(gp('tracking/resume_gap_sec', 0.6))
        self.internal_size = int(gp('tracking/cutie_max_internal_size', 640))

        self.depth_min = float(gp('depth/min_m', 0.1))
        self.depth_max = float(gp('depth/max_m', 3.0))
        self.min_depth_fraction = float(gp('depth/min_valid_fraction', 0.4))
        self.bottom_k = max(5, int(gp('depth/bottom_k', 20)))
        self.root_band_px = max(2, int(gp('depth/root_band_px', 10)))
        self.max_depth_spread = float(gp('depth/max_root_spread_m', 0.05))

        self.yolo_every = max(1, int(gp('policy/yolo_every_n_frames', 5)))
        self.pbvs_min_score = float(gp('policy/pbvs_min_score',
                                     rospy.get_param('/PBVS_server/confidence_minimum', 0.2)))
        self.foreground_gap = float(gp('policy/min_front_gap_m', 0.015))
        self.min_overlap_pixels = max(5, int(gp('policy/min_overlap_pixels', 20)))
        self.min_front_fraction = float(gp('policy/min_front_fraction', 0.25))
        self.frond_confirm_checks = max(1, int(gp('policy/frond_confirm_checks', 3)))
        self.policy_clear_checks = max(1, int(gp('policy/clear_checks', 2)))

        self.show_rgb_win = bool(gp('show_rgb_window', True))
        self.show_depth_win = bool(gp('show_depth_window', False))
        self.display_conf = float(gp('display/det_conf', 0.45))
        self.display_all = bool(gp('display/show_detections', False))
        self.rgb_win_name = gp('rgb_win_name', 'RGB-Cutie-V24')
        self.depth_win_name = gp('depth_win_name', 'Depth-Cutie-V24')
        self.rgb_win_xy = gp('rgb_window_xy', [100, 500])
        self.depth_win_xy = gp('depth_window_xy', [100, 100])
        self.max_depth_mm = float(gp('max_depth_mm', 2000.0))
        self.colormap_id = int(gp('colormap', 2))
        self.invert_colormap = bool(gp('invert_colormap', False))

    def reset_session(self, reason):
        # 單一核心狀態：'SEARCH_FRUIT', 'TRACK_FRUIT', 'TRACK_FROND'
        self.state = 'SEARCH_FRUIT'
        self.mode = 'fruit'
        self.pbvs_locked = False
        self.manual_hold = False
        self.hold_seen_disabled = False

        # 追蹤與平滑狀態
        self.active_mask = None
        self.active_bbox = None
        self.pose = None
        self.root_pixel = None
        self.close_raw_pose = None
        self._last_close_valid = None
        self._snapshot_reason = "no pair"
        self.previous_good_mask = None
        self.previous_good_pose = None
        self.last_3d_pos = None
        self.last_3d_time = None
        self.good_count = 0
        self.miss_count = 0
        self.frame_count = 0
        self.det_score = 0.0

        # 搜尋與遮蔽確認狀態
        self.candidate_bbox = None
        self.candidate_count = 0
        self.last_detections = None
        self.frond_cand_bbox = None
        self.frond_cand_mask = None
        self.frond_hit_count = 0
        self.clear_count = 0
        self.status = 'SEARCH: ' + reason

        if reason != 'harvest done':
            with self.data_lock:
                if self._display_phase != 'dead_reckoning':
                    self._display_last_depth = None

        self.reset_cutie()
        rospy.loginfo('[V24 RESET] %s', reason)

    def reset_cutie(self):
        if self.cutie_processor is not None:
            self.cutie_processor.clear_memory()
        self.cutie_processor = self.InferenceCore(self.cutie_net, cfg=self.cutie_net.cfg)
        self.cutie_processor.max_internal_size = self.internal_size

    # ==================== 模型載入與推論 ====================

    def load_detector(self, model_path):
        if not os.path.isfile(model_path):
            raise FileNotFoundError(f'找不到 YOLO 模型: {model_path}')
        ext = os.path.splitext(model_path)[1].lower()
        if ext == '.onnx':
            det = YOLO(model_path, task='detect')
            device = 0 if torch.cuda.is_available() else 'cpu'
            rospy.loginfo(f'[YOLO] Loaded ONNX: {model_path} (device={device})')
            return det, device
        det = YOLO(model_path)
        device = 0 if torch.cuda.is_available() else 'cpu'
        if device == 0:
            det.to('cuda:0')
        rospy.loginfo(f'[YOLO] Loaded PT: {model_path} (device={device})')
        return det, device

    def yolo_detect(self, img_bgr, conf):
        empty = (np.empty((0, 4), np.float32), np.empty((0,), np.float32), np.empty((0,), np.int32))
        if img_bgr is None:
            return empty
        try:
            r = self.detector.predict(
                source=img_bgr, imgsz=self.det_imgsz, conf=conf,
                device=self.det_device, verbose=False)[0]
        except Exception as e:
            rospy.logwarn_throttle(1.0, f'[YOLO] predict error: {e}')
            return empty
        if r.boxes is None or len(r.boxes) == 0:
            return empty
        xyxy = r.boxes.xyxy.cpu().numpy().astype(np.float32)
        sc = r.boxes.conf.cpu().numpy().astype(np.float32)
        cl = r.boxes.cls.cpu().numpy().astype(np.int32)
        H, W = img_bgr.shape[:2]
        valid = (np.isfinite(xyxy).all(axis=1) & np.isfinite(sc) &
                 ((xyxy[:, 2] - xyxy[:, 0]) > 2) & ((xyxy[:, 3] - xyxy[:, 1]) > 2) &
                 (xyxy[:, 2] > 0) & (xyxy[:, 3] > 0) & (xyxy[:, 0] < W - 1) & (xyxy[:, 1] < H - 1))
        if not np.any(valid):
            return empty
        return xyxy[valid], sc[valid], cl[valid]

    def segment_sam2(self, bbox):
        """使用 SAM2 對單一 BBox 進行分割，並保留 ROI 內最大連通區。"""
        if bbox is None or self.color is None:
            return None
        H, W = self.color.shape[:2]
        x1, y1, x2, y2 = self.clip_xyxy(bbox, W, H).astype(int)
        if x2 <= x1 or y2 <= y1:
            return None
        try:
            res = self.sam2_model(self.color, bboxes=[[x1, y1, x2, y2]],
                                  imgsz=self.det_imgsz, device=self.det_device, verbose=False)
            if not res or res[0].masks is None:
                return None
            m = res[0].masks.data.cpu().numpy()
            if m.size == 0:
                return None
            m2 = m[0] if m.ndim == 3 else m
            if m2.shape != (H, W):
                m2 = cv2.resize(m2.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
            mask = (m2 > 0)
            roi = np.zeros((H, W), dtype=bool)
            roi[y1:y2, x1:x2] = True
            mask &= roi
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            if n <= 1:
                return None
            largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
            mask = (labels == largest)
            return mask if int(mask.sum()) >= 50 else None
        except Exception as e:
            rospy.logwarn(f'[SAM2] inference error: {e}')
            return None

    def cutie_step(self, init_mask=None):
        label = 1 if self.mode == 'fruit' else 2
        t0 = time.monotonic()
        img = F.to_tensor(cv2.cvtColor(self.color, cv2.COLOR_BGR2RGB)).cuda().float()
        with torch.inference_mode(), torch.cuda.amp.autocast():
            if init_mask is not None:
                self.reset_cutie()
                init_t = torch.from_numpy(init_mask.astype(np.int64) * label).cuda().long()
                prob = self.cutie_processor.step(img, init_t, objects=[label])
            else:
                prob = self.cutie_processor.step(img)
            out = self.cutie_processor.output_prob_to_mask(prob)
        m = (out.squeeze().detach().cpu().numpy() == label)
        dt_ms = (time.monotonic() - t0) * 1000.0
        self._cutie_ms_ema = dt_ms if self._cutie_ms_ema == 0.0 else (0.25 * dt_ms + 0.75 * self._cutie_ms_ema)
        return m if m.shape == self.depth_m.shape else None

    # ==================== 幾何與深度工具 ====================

    @staticmethod
    def clip_xyxy(xyxy, W, H):
        x1, y1, x2, y2 = map(float, xyxy)
        return np.array([max(0, x1), max(0, y1), min(W - 1, x2), min(H - 1, y2)], dtype=np.float32)

    @staticmethod
    def bbox_iou(a, b):
        if a is None or b is None:
            return 0.0
        x1, y1 = max(a[0], b[0]), max(a[1], b[1])
        x2, y2 = min(a[2], b[2]), min(a[3], b[3])
        inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
        ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
        return inter / max(aa + ab - inter, 1e-6)

    @staticmethod
    def mask_bbox(mask):
        yy, xx = np.where(mask)
        if len(xx) == 0:
            return None
        return np.array([xx.min(), yy.min(), xx.max() + 1, yy.max() + 1], dtype=np.float32)

    def valid_depth(self):
        return np.isfinite(self.depth_m) & (self.depth_m > self.depth_min) & (self.depth_m < self.depth_max)

    def bbox_depth_median(self, bbox, sample_ratio=0.45):
        if self.depth_m is None or bbox is None:
            return None
        H, W = self.depth_m.shape[:2]
        x1, y1, x2, y2 = self.clip_xyxy(bbox, W, H).astype(int)
        if x2 <= x1 or y2 <= y1:
            return None
        bw, bh = x2 - x1, y2 - y1
        cx1 = int(x1 + (1.0 - sample_ratio) * 0.5 * bw)
        cx2 = int(x2 - (1.0 - sample_ratio) * 0.5 * bw)
        cy1 = int(y1 + (1.0 - sample_ratio) * 0.5 * bh)
        cy2 = int(y2 - (1.0 - sample_ratio) * 0.5 * bh)
        roi = self.depth_m[cy1:cy2, cx1:cx2]
        vals = roi[(roi > self.depth_min) & (roi < self.depth_max)]
        return float(np.median(vals)) if vals.size >= 15 else None

    def mask_depth_median(self, mask):
        if mask is None:
            return None
        vals = self.depth_m[mask & self.valid_depth()]
        return float(np.median(vals)) if vals.size >= 15 else None

    def _backproject_uvz(self, u, v, z):
        fx, fy = self.K[0, 0], self.K[1, 1]
        cx, cy = self.K[0, 2], self.K[1, 2]
        return np.array([(float(u) - cx) * z / fx, (float(v) - cy) * z / fy, float(z)], dtype=np.float64)

    @staticmethod
    def _normalize_vec(v, fallback):
        v = np.asarray(v, dtype=np.float64)
        n = np.linalg.norm(v)
        return np.asarray(fallback, dtype=np.float64) if (n < 1e-9 or not np.isfinite(n)) else (v / n)

    def get_predicted_pos(self, now):
        if self.last_3d_pos is None or self.last_3d_time is None:
            return None
        dt = (now - self.last_3d_time).to_sec()
        if dt <= 0 or dt > 0.5:
            return self.last_3d_pos
        vx, vy, wz = self.current_twist.linear.x, self.current_twist.linear.y, self.current_twist.angular.z
        if abs(vx) < 1e-4 and abs(vy) < 1e-4 and abs(wz) < 1e-4:
            return self.last_3d_pos
        try:
            self.tf_listener.waitForTransform('base_link', self.camera_tf, rospy.Time(0), rospy.Duration(0.05))
            trans, rot = self.tf_listener.lookupTransform('base_link', self.camera_tf, rospy.Time(0))
            T_b_c = tf.transformations.quaternion_matrix(rot)
            T_b_c[0:3, 3] = trans
            P_b = T_b_c @ np.append(self.last_3d_pos, 1.0)
            P_b[0] -= vx * dt
            P_b[1] -= vy * dt
            c, s = np.cos(-wz * dt), np.sin(-wz * dt)
            P_b[0], P_b[1] = P_b[0] * c - P_b[1] * s, P_b[0] * s + P_b[1] * c
            return (np.linalg.inv(T_b_c) @ P_b)[:3]
        except Exception:
            return self.last_3d_pos

    def root_pose(self, mask):
        """計算遮罩底部的 3D 切割點與朝向矩陣。"""
        yy, xx = np.where(mask)
        if len(xx) < 50:
            return None, None, 'mask too small'
        bottom = int(yy.max())
        band = yy >= (bottom - self.root_band_px)
        by, bx = yy[band], xx[band]
        zz = self.depth_m[by, bx]
        valid = np.isfinite(zz) & (zz > self.depth_min) & (zz < self.depth_max)
        if valid.sum() < 8 or valid.mean() < self.min_depth_fraction:
            return None, None, 'bottom depth invalid'
        by, bx, zz = by[valid], bx[valid], zz[valid]
        inds = np.argsort(by)[-self.bottom_k:]
        by, bx, zz = by[inds], bx[inds], zz[inds]
        if (np.percentile(zz, 90) - np.percentile(zz, 10)) > self.max_depth_spread:
            return None, None, 'bottom depth inconsistent'
        j = int(np.argmin((bx - np.median(bx))**2 + (by - np.median(by))**2))
        u, v, z = int(bx[j]), int(by[j]), float(np.median(zz))
        p = self._backproject_uvz(u, v, z)

        upper = yy <= np.percentile(yy, 20)
        uz = self.depth_m[yy[upper], xx[upper]]
        uv = np.isfinite(uz) & (uz > self.depth_min) & (uz < self.depth_max)
        y_axis = np.array([0.0, -1.0, 0.0])
        if uv.sum() >= 8:
            top = self._backproject_uvz(np.median(xx[upper][uv]), np.median(yy[upper][uv]), np.median(uz[uv]))
            y_axis = self._normalize_vec(top - p, y_axis)
        ray = self._normalize_vec(p, [0.0, 0.0, 1.0])
        z_axis = ray - np.dot(ray, y_axis) * y_axis
        if np.linalg.norm(z_axis) < 1e-6:
            base = np.eye(3)[int(np.argmin(np.abs(y_axis)))]
            z_axis = base - np.dot(base, y_axis) * y_axis
        z_axis = self._normalize_vec(z_axis, [0.0, 0.0, 1.0])
        x_axis = self._normalize_vec(np.cross(y_axis, z_axis), [1.0, 0.0, 0.0])
        z_axis = np.cross(x_axis, y_axis)
        T = np.eye(4)
        T[:3, :3] = np.column_stack((x_axis, y_axis, z_axis))
        T[:3, 3] = p
        return T, (u, v), 'OK'

    # ==================== 核心狀態機邏輯 ====================

    def select_fruit_bbox(self, boxes, scores):
        if len(boxes) == 0:
            return None, 0.0
        mode = self.det_select_mode_current
        if mode == 'score':
            j = int(np.argmax(scores))
            return boxes[j], float(scores[j])
        if mode == 'middle':
            H, W = self.color.shape[:2]
            cx_img, cy_img = W * 0.5, H * 0.5
            dists = [math.hypot(0.5 * (b[0] + b[2]) - cx_img, 0.5 * (b[1] + b[3]) - cy_img) for b in boxes]
            min_d = min(dists)
            cands = [i for i, d in enumerate(dists) if d <= min_d + self.middle_depth_tie_px]
            best_i, best_z = None, 1e9
            for i in cands:
                z = self.bbox_depth_median(boxes[i])
                if z is not None and z < best_z:
                    best_z, best_i = z, i
            j = best_i if best_i is not None else int(max(cands, key=lambda i: scores[i]))
            return boxes[j], float(scores[j])
        # nearest_depth
        best_i, best_z = -1, 1e9
        for i, b in enumerate(boxes):
            z = self.bbox_depth_median(b)
            if z is not None and z < best_z:
                best_z, best_i = z, i
        j = best_i if best_i >= 0 else int(np.argmax(scores))
        return boxes[j], float(scores[j])

    def step_search_fruit(self):
        boxes, scores, classes = self.yolo_detect(self.color, self.det_conf)
        self.last_detections = (boxes, scores, classes)
        idx = np.where(classes == self.cls_fruit)[0]
        if len(idx) == 0:
            self.candidate_bbox = None
            self.candidate_count = 0
            self.status = 'SEARCH: no fruit'
            return

        f_boxes, f_scores = boxes[idx], scores[idx]
        bbox, score = None, 0.0
        if self.candidate_bbox is not None:
            ious = [self.bbox_iou(b, self.candidate_bbox) for b in f_boxes]
            best_i = int(np.argmax(ious))
            if ious[best_i] >= self.assoc_iou:
                bbox, score = f_boxes[best_i], float(f_scores[best_i])
        if bbox is None:
            bbox, score = self.select_fruit_bbox(f_boxes, f_scores)

        same = self.bbox_iou(bbox, self.candidate_bbox) >= self.assoc_iou
        self.candidate_count = (self.candidate_count + 1) if same else 1
        self.candidate_bbox = bbox.copy()
        self.status = f'VERIFY FRUIT {self.candidate_count}/{self.init_det_patience}'
        if self.candidate_count < self.init_det_patience:
            return

        # ROI 穩定 -> 執行單次 SAM2 分割並交給 Cutie
        self._show_segmentation_stage('fruit', bbox)
        mask = self.segment_sam2(bbox)
        if mask is None:
            self.candidate_count = 0
            self.status = 'WAIT: fruit SAM2 failed'
            return

        self.state = 'TRACK_FRUIT'
        self.mode = 'fruit'
        self.det_score = max(score, self.pbvs_min_score)
        self.good_count = 0
        self.miss_count = 0
        self.frame_count = 0
        self.clear_count = 0
        self.frond_hit_count = 0
        self.update_tracking_mask(self.cutie_step(init_mask=mask))
        rospy.loginfo('[V24] Fruit initialized -> TRACK_FRUIT (score=%.2f)', self.det_score)

    def update_tracking_mask(self, mask):
        """更新 Cutie 遮罩與 3D 切割點；內建單幀容錯緩衝。"""
        self.close_raw_pose = None
        if mask is not None:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
            if n > 1:
                if self.previous_good_mask is not None:
                    counts = np.bincount(labels[self.previous_good_mask].ravel(), minlength=n)
                    counts[0] = 0
                    k = int(np.argmax(counts)) if counts.max() > 0 else (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
                else:
                    k = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
                mask = (labels == k)

        valid_mask = (mask is not None and int(mask.sum()) >= 50)
        if valid_mask and self.previous_good_mask is not None:
            area_ratio = mask.sum() / max(1, self.previous_good_mask.sum())
            bb = self.mask_bbox(mask)
            if not (1.0 / self.max_area_ratio <= area_ratio <= self.max_area_ratio) or \
               self.bbox_iou(bb, self.mask_bbox(self.previous_good_mask)) < self.assoc_iou:
                valid_mask = False

        if not valid_mask:
            self._handle_track_miss('mask lost or jumped')
            return False

        self.active_mask = mask
        self.active_bbox = self.mask_bbox(mask)
        T, pixel, reason = self.root_pose(mask)
        if T is None:
            self._handle_track_miss(reason)
            return False

        raw_pose = T.copy()
        if self.previous_good_pose is not None:
            pred = self.get_predicted_pos(rospy.Time.now())
            ref = self.previous_good_pose[:3, 3] if pred is None else pred
            if np.linalg.norm(T[:3, 3] - ref) > self.max_jump_m:
                self._handle_track_miss('3D jump')
                return False
            T[:3, 3] = self.ema_alpha * T[:3, 3] + (1.0 - self.ema_alpha) * ref

        self.miss_count = 0
        self.pose = T
        self.close_raw_pose = raw_pose
        self.root_pixel = pixel
        self.previous_good_mask = mask.copy()
        self.previous_good_pose = T.copy()
        self.last_3d_pos = T[:3, 3].copy()
        self.last_3d_time = rospy.Time.now()
        self.good_count += 1
        self.status = 'TRACKING' if self.good_count >= self.confirm_frames else 'VERIFYING'
        return True

    def _handle_track_miss(self, reason):
        """容錯緩衝：連續遺失未達 max_miss_frames 前，保留上次平滑姿態不歸零。"""
        self.miss_count += 1
        if self.miss_count <= self.max_miss_frames and self.pose is not None:
            self.status = f'HOLD ({self.miss_count}/{self.max_miss_frames}): {reason}'
            return
        self.pose = None
        self.good_count = 0
        self.status = 'WAIT: ' + reason
        if not self.pbvs_locked and self.miss_count >= self.max_miss_frames * 3:
            self.reset_session('tracking lost: ' + reason)

    def check_frond_occlusion(self):
        """全程遮蔽檢查：確認無遮擋才允許果串移動；先用 YOLO 框 + 深度快篩，最多只對最靠前的 1 根跑 SAM2。"""
        if self.state != 'TRACK_FRUIT' or self.pbvs_locked or self.active_mask is None:
            return
        fruit_z = self.mask_depth_median(self.active_mask)
        if fruit_z is None:
            return

        boxes, scores, classes = self.yolo_detect(self.color, self.monitor_conf)
        self.last_detections = (boxes, scores, classes)
        frond_idx = np.where((classes == self.cls_frond) & (scores >= self.pbvs_min_score))[0]

        H, W = self.depth_m.shape[:2]
        kernel = np.ones((17, 17), np.uint8)
        near_fruit = cv2.dilate(self.active_mask.astype(np.uint8), kernel).astype(bool)
        valid_d = self.valid_depth()

        # 步驟 1：純深度快篩，找出「與果串重疊且比果串近」的最前排葉莖
        best_cand = None
        best_z = 1e9
        for i in frond_idx:
            bb = self.clip_xyxy(boxes[i], W, H).astype(int)
            roi = np.zeros((H, W), dtype=bool)
            roi[bb[1]:bb[3], bb[0]:bb[2]] = True
            overlap = roi & near_fruit
            if int(overlap.sum()) < self.min_overlap_pixels:
                continue
            ov_vals = self.depth_m[overlap & valid_d]
            if ov_vals.size < self.min_overlap_pixels:
                continue
            front_frac = float(np.mean(ov_vals <= (fruit_z - self.foreground_gap)))
            if front_frac >= self.min_front_fraction:
                z_med = float(np.median(ov_vals))
                if z_med < best_z:
                    best_z = z_med
                    best_cand = (boxes[i].copy(), float(scores[i]))

        if best_cand is None:
            self.frond_hit_count = max(0, self.frond_hit_count - 1)
            if self.frond_hit_count == 0:
                self.frond_cand_bbox = None
            self.clear_count = min(self.clear_count + 1, self.policy_clear_checks)
            if self.clear_count < self.policy_clear_checks:
                self.status = f'CHECK CLEAR {self.clear_count}/{self.policy_clear_checks}'
            return

        # 步驟 2：只對這 1 根最靠前的葉莖跑 SAM2 確認實際遮罩
        cand_bbox, cand_score = best_cand
        mask = self.segment_sam2(cand_bbox)
        if mask is None:
            return
        contact = mask & near_fruit & valid_d
        if int(contact.sum()) < self.min_overlap_pixels:
            return
        c_vals = self.depth_m[contact]
        if float(np.mean(c_vals <= (fruit_z - self.foreground_gap))) < self.min_front_fraction:
            return

        # 累積同根葉莖確認次數
        same_frond = (self.frond_cand_bbox is not None and
                      self.bbox_iou(cand_bbox, self.frond_cand_bbox) >= self.assoc_iou)
        self.frond_hit_count = (self.frond_hit_count + 1) if same_frond else 1
        self.frond_cand_bbox = cand_bbox.copy()
        self.frond_cand_mask = mask
        self.clear_count = 0
        self.status = f'VERIFY FROND {self.frond_hit_count}/{self.frond_confirm_checks}'
        rospy.loginfo('[V24 FROND CHECK] hit=%d/%d z=%.2fm (fruit=%.2fm)',
                      self.frond_hit_count, self.frond_confirm_checks, best_z, fruit_z)

        if self.frond_hit_count >= self.frond_confirm_checks:
            self._switch_to_frond(cand_bbox, mask, cand_score)

    def _switch_to_frond(self, bbox, mask, score):
        self._show_segmentation_stage('frond', bbox)
        self.state = 'TRACK_FROND'
        self.mode = 'frond'
        self.det_score = max(score, self.pbvs_min_score)
        self.pose = None
        self.previous_good_pose = None
        self.previous_good_mask = None
        self.last_3d_pos = None
        self.last_3d_time = None
        self.good_count = 0
        self.miss_count = 0
        self.frond_cand_bbox = None
        self.frond_cand_mask = None
        self.update_tracking_mask(self.cutie_step(init_mask=mask))
        rospy.logwarn('[V24 MODE SWITCH] fruit -> frond (score=%.2f)', self.det_score)

    def output_ready(self):
        if not self.allowed or self.manual_hold:
            return False
        if self.pose is None or self.good_count < self.confirm_frames:
            return False
        if self.state == 'TRACK_FRUIT' and not self.pbvs_locked:
            # 必須先判斷完遮蔽且確認無遮擋，才允許輸出果串控制讓車體移動
            if self.frond_hit_count > 0 or self.clear_count < self.policy_clear_checks:
                return False
        return True

    # ==================== ROS Callbacks 與指令處理 ====================

    def _camera_stamp_ok(self, stamp, stream):
        age = rospy.Time.now().to_sec() - stamp
        rospy.loginfo_throttle(2.0, '[V26 CAMERA AGE %s] ingress=%.3fs', stream, age)
        if not math.isfinite(age) or not 0.0 <= age <= 0.8:
            rospy.logwarn_throttle(1.0, '[V26 CAMERA STALE %s] age=%.3fs; drop, do not restamp', stream, age)
            return False
        return True

    def imageCallback(self, msg):
        try:
            stamp = msg.header.stamp.to_sec()
            received = time.monotonic()
            if not self._camera_stamp_ok(stamp, 'RGB'):
                return
            im = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self.data_lock:
                self.rgb_packet = (im, stamp, received, msg.header.frame_id)
                self._rgb_recent.append(self.rgb_packet)
        except Exception as e:
            rospy.logwarn_throttle(1.0, '[RGB] %s', e)

    def depthCallback(self, msg):
        try:
            stamp = msg.header.stamp.to_sec()
            received = time.monotonic()
            if not self._camera_stamp_ok(stamp, 'DEPTH'):
                return
            d = self.bridge.imgmsg_to_cv2(msg, 'passthrough').astype(np.float32)
            if msg.encoding.upper() in ('16UC1', 'TYPE_16UC1'):
                d *= 0.001
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            with self.data_lock:
                self.depth_packet = (d, stamp, received)
                self._depth_recent.append(self.depth_packet)
        except Exception as e:
            rospy.logwarn_throttle(1.0, '[DEPTH] %s', e)

    def infoCallback(self, msg):
        if msg.K[0] > 0 and msg.K[4] > 0:
            with self.data_lock:
                self.K = np.asarray(msg.K, dtype=np.float64).reshape(3, 3)

    def cmd_vel_callback(self, msg):
        self.current_twist = msg

    def detectionCallback(self, msg):
        with self.data_lock:
            self.pending_detection = (bool(msg.detection_allowed), str(msg.det_select_mode).strip().lower())

    def harvestDoneCallback(self, msg):
        if msg.data:
            with self.data_lock:
                self.pending_harvest = True

    def handle_commands(self):
        with self.data_lock:
            done, cmd = self.pending_harvest, self.pending_detection
            self.pending_harvest = False
            self.pending_detection = None

        if done:
            self.reset_session('harvest done')
            self.allowed = (self.yolo_start_mode == 'immediate' and self.allowed and not (cmd and not cmd[0]))
            return

        if cmd is None:
            return
        allowed, mode = cmd
        if mode not in ('score', 'nearest_depth', 'middle'):
            mode = 'score'
        old_allowed, old_mode = self.allowed, self.det_select_mode_current
        self.allowed = allowed
        self.det_select_mode_current = mode

        if self.manual_hold:
            if not allowed:
                self.hold_seen_disabled = True
            if allowed and mode in ('nearest_depth', 'score') and (self.hold_seen_disabled or old_mode == 'middle'):
                self.reset_session('PBVS search restart')
            return

        if allowed and mode == 'middle' and not self.pbvs_locked:
            if self.output_ready():
                self.pbvs_locked = True
                self.status = 'LOCKED'
                rospy.logwarn('[V24 LOCK] target locked: %s', self.mode)
        elif allowed and mode in ('nearest_depth', 'score') and self.pbvs_locked:
            self.reset_session('PBVS returned to search')

        if allowed and not old_allowed:
            if self._last_active_wall is not None and (time.monotonic() - self._last_active_wall) > self.resume_gap:
                if not self.pbvs_locked:
                    self.reset_session('resume after pause')

    def publish_result(self, ready=False, state_str=None):
        msg = Confidence()
        msg.stamp = rospy.Time.now()
        msg.frame_id = self.fruit_name if self.mode == 'fruit' else self.frond_name
        msg.state = self.mode + ':' + (state_str or ('STABLE' if ready else 'WAITING'))
        msg.object_detection = bool(ready)
        msg.object_IoU = float(self.det_score) if ready else 0.0
        if ready and self.pose is not None:
            p = self.pose[:3, 3]
            q = tf.transformations.quaternion_from_matrix(self.pose)
            msg.position = Point(*map(float, p))
            msg.orientation = Quaternion(*map(float, q))
            self.tf_broadcaster.sendTransform(
                tuple(map(float, p)), tuple(map(float, q)),
                rospy.Time.now(), msg.frame_id, self.camera_tf)
        else:
            msg.position = Point(0.0, 0.0, 0.0)
            msg.orientation = Quaternion(0.0, 0.0, 0.0, 1.0)
        self.conf_pub.publish(msg)
        # V2.6: 原始量測，僅供近距離 PBVS 使用；禁止沿用 miss buffer 或 EMA。
        raw = Confidence()
        raw.stamp = rospy.Time.from_sec(self._last_stamp[0]) if self._last_stamp and self._last_stamp[0] > 0 else rospy.Time(0)
        raw.frame_id = msg.frame_id
        fresh = (self._last_stamp is not None and
                 time.monotonic() - self._last_stamp[1] <= self.sensor_timeout and
                 0.0 <= rospy.Time.now().to_sec() - self._last_stamp[0] <= 0.8)
        edge_ok = False
        if self.root_pixel is not None and self.color is not None:
            u, v = self.root_pixel
            h, w = self.color.shape[:2]
            edge_ok = 4 <= u < w - 4 and 4 <= v < h - 4
        valid = bool(ready and fresh and self.pbvs_locked and self.miss_count == 0
                     and self.close_raw_pose is not None and edge_ok
                     and raw.stamp.to_sec() > 0)
        raw.state = self.mode + (':STABLE' if valid else ':WAITING')
        raw.object_detection = valid
        raw.object_IoU = float(self.det_score) if valid else 0.0
        if valid:
            raw.position = Point(*map(float, self.close_raw_pose[:3, 3]))
            raw.orientation = Quaternion(*map(float, tf.transformations.quaternion_from_matrix(self.close_raw_pose)))
        else:
            raw.position = Point(0., 0., 0.)
            raw.orientation = Quaternion(0., 0., 0., 1.)
        self.close_raw_pub.publish(raw)
        # 只記錄真實發布過的有效量測，不更新舊量測時間。
        self._last_close_valid = (raw.stamp.to_sec(), self._last_stamp[1]) if valid else None
        if self.allowed and self.pbvs_locked:
            if valid:
                rospy.loginfo_throttle(2.0, '[V26 RAW OK] kind=%s age=%.3fs root=%s depth=%.1fmm',
                                       self.mode, (rospy.Time.now()-raw.stamp).to_sec(),
                                       self.root_pixel, raw.position.z*1000.0)
            else:
                rospy.logwarn_throttle(0.5, '[V26 RAW INVALID] ready=%s fresh=%s miss=%d raw_pose=%s edge=%s stamp=%.6f status=%s',
                                       ready, fresh, self.miss_count, self.close_raw_pose is not None,
                                       edge_ok, raw.stamp.to_sec(), self.status)

    # ==================== GUI 顯示 ====================

    def display_stage_callback(self, msg):
        fields = str(msg.data).strip().lower().split(':', 1)
        phase = fields[0]
        kind = fields[1] if len(fields) == 2 else None
        if phase not in ('idle', 'vision', 'servoing', 'dead_reckoning', 'error'):
            return
        with self.data_lock:
            old = self._display_phase
            if phase == 'dead_reckoning' and kind in ('fruit', 'frond'):
                if old != phase or self._display_kind != kind:
                    last = self._display_last_depth
                    self._display_frozen_depth = last[1] if (last and last[0] == kind) else None
            else:
                self._display_frozen_depth = None
                if phase in ('idle', 'error') or (old in ('idle', 'error', 'dead_reckoning') and old != phase):
                    self._display_last_depth = None
            self._display_phase, self._display_kind = phase, kind

    def _display_readout(self, segmentation_kind=None):
        with self.data_lock:
            phase, kind = self._display_phase, self._display_kind
            if phase == 'dead_reckoning' and kind:
                return kind.title() + ' Dead Reckoning', self._display_frozen_depth
            if self.manual_hold:
                return 'Vision Paused', None
            if phase == 'error':
                return 'PBVS Error - Waiting', None
            if not self.allowed:
                return 'Navigation Mode', None
            if segmentation_kind is not None:
                return segmentation_kind.title() + ' Segmentation Mode', None
            if self.state == 'SEARCH_FRUIT':
                return 'Fruit Detection Mode', None
            if self.state == 'TRACK_FRUIT' and self.frond_cand_bbox is not None and not self.pbvs_locked:
                mode_text = 'Frond Detection Mode'
            elif self.output_ready():
                mode_text = self.mode.title() + (' Servoing Mode' if phase == 'servoing' else ' Pose Mode')
            else:
                mode_text = self.mode.title() + ' Pose Mode'

            z = None
            if self.pose is not None and math.isfinite(self.pose[2, 3]) and self.pose[2, 3] > 0:
                z = float(self.pose[2, 3])
                self._display_last_depth = (self.mode, z)
            return mode_text, z

    def _paint_display(self, vis, segmentation_kind=None):
        mode, z = self._display_readout(segmentation_kind)
        dist_str = '--.- cm' if z is None else f'{100.0 * z:.1f} cm'
        h, w = vis.shape[:2]

        if self._font_path:
            rgb = cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)
            pil_img = PILImage.fromarray(rgb)
            draw = ImageDraw.Draw(pil_img)

            inner_bold = 2      # 黃/紅字本體額外加粗（想更粗可改 4 或 5）
            outer_border = 5    # 黑色外框厚度
            total_stroke = inner_bold + outer_border

            def draw_extra_bold(pos, text, font, color):
                # 1. 先畫最外層黑色邊框
                draw.text(pos, text, font=font, fill=(0, 0, 0),
                          stroke_width=total_stroke, stroke_fill=(0, 0, 0))
                # 2. 再用同色描邊把字體本體撐粗
                draw.text(pos, text, font=font, fill=color,
                          stroke_width=inner_bold, stroke_fill=color)

            # 左上角模式文字（黃色）
            mode_px = 110
            mode_font = self._get_pil_font(mode_px)
            bbox = draw.textbbox((0, 0), mode, font=mode_font, stroke_width=total_stroke)
            mw = bbox[2] - bbox[0]
            if mw > w - 24:
                mode_px = max(20, int(mode_px * (w - 24) / max(1, mw)))
                mode_font = self._get_pil_font(mode_px)
            draw_extra_bold((12, 8), mode, mode_font, (255, 255, 0))

            # 右下角距離文字（紅色）
            dist_font = self._get_pil_font(110)
            db = draw.textbbox((0, 0), dist_str, font=dist_font, stroke_width=total_stroke)
            dw, dh = db[2] - db[0], db[3] - db[1]
            dx = max(4, w - dw - 14 - db[0])
            dy = max(4, h - dh - 14 - db[1])
            draw_extra_bold((dx, dy), dist_str, dist_font, (255, 0, 0))

            vis[:] = cv2.cvtColor(np.asarray(pil_img), cv2.COLOR_RGB2BGR)
            return vis

        # 備援：無 TrueType 字型時退回 OpenCV
        font, thick = cv2.FONT_HERSHEY_COMPLEX, 5

        def put_text(val, org, sz, color):
            cv2.putText(vis, val, org, font, sz, (0, 0, 0), thick + 4, cv2.LINE_AA)
            cv2.putText(vis, val, org, font, sz, color, thick, cv2.LINE_AA)

        mode_scale = 3.0
        mw = cv2.getTextSize(mode, font, mode_scale, thick)[0][0]
        if mw > w - 24:
            mode_scale *= (w - 24) / max(1, mw)
        put_text(mode, (12, 12 + int(20 * mode_scale)), mode_scale, (0, 255, 255))

        (tw, th), base = cv2.getTextSize(dist_str, font, 3.0, thick)
        put_text(dist_str, (max(4, w - tw - 14), max(th + 4, h - base - 12)), 3.0, (0, 0, 255))
        return vis

    def _show_segmentation_stage(self, kind, bbox):
        if not self.show_rgb_win or self.color is None:
            return
        vis = self.color.copy()
        x1, y1, x2, y2 = [int(t) for t in bbox]
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)
        self.window_create()
        cv2.imshow(self.rgb_win_name, self._paint_display(vis, kind))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), ord('t'), ord('d')):
            self._display_pending_key = key

    def window_create(self):
        if self.show_rgb_win and not self._rgb_win_created:
            cv2.namedWindow(self.rgb_win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.rgb_win_name, *self._rgb_initial_size)
            cv2.moveWindow(self.rgb_win_name, int(self.rgb_win_xy[0]), int(self.rgb_win_xy[1]))
            self._rgb_win_created = True
        if self.show_depth_win and not self._depth_win_created:
            cv2.namedWindow(self.depth_win_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.depth_win_name, *self._depth_initial_size)
            cv2.moveWindow(self.depth_win_name, int(self.depth_win_xy[0]), int(self.depth_win_xy[1]))
            self._depth_win_created = True

    def draw(self):
        with self.data_lock:
            display_dead = (self._display_phase == 'dead_reckoning')
            rgb_pkt = self.rgb_packet
        if display_dead or not self.allowed or self.manual_hold:
            now = time.monotonic()
            if rgb_pkt is not None and (now - rgb_pkt[2]) <= self.sensor_timeout:
                vis = rgb_pkt[0].copy()
            else:
                vis = np.zeros((720, 1280, 3), dtype=np.uint8)
            self._pump_windows(self._paint_display(vis), None)
            return

        if self.color is None:
            return
        vis = self.color.copy()
        if self.last_detections is not None and (self.display_all or self.active_mask is None):
            boxes, scores, classes = self.last_detections
            for bb, sc, cl in zip(boxes, scores, classes):
                if sc < self.display_conf:
                    continue
                x1, y1, x2, y2 = [int(t) for t in bb]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
                cv2.putText(vis, f'{cl}:{sc:.2f}', (x1, max(0, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if self.active_mask is not None:
            color_img = np.zeros_like(vis)
            color_img[:] = (0, 255, 255)
            m = self.active_mask.astype(np.uint8) * 255
            vis = cv2.addWeighted(vis, 1.0, cv2.bitwise_and(color_img, color_img, mask=m),
                                  0.28 if self.mode == 'fruit' else 0.35, 0)
            if self.active_bbox is not None:
                x1, y1, x2, y2 = [int(t) for t in self.active_bbox]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 3)

        if self.state == 'TRACK_FRUIT' and self.frond_cand_bbox is not None:
            x1, y1, x2, y2 = [int(t) for t in self.frond_cand_bbox]
            cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 165, 255), 2)
            cv2.putText(vis, 'VERIFY FROND', (x1, max(0, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 165, 255), 2)

        if self.pose is not None and self.root_pixel is not None:
            cv2.circle(vis, self.root_pixel, 6, (0, 0, 255), -1)

        self._paint_display(vis)
        rospy.loginfo_throttle(2.0, '[V24] state=%s status=%s ready=%s cutie=%.1fms fps=%.1f',
                               self.state, self.status, self.output_ready(),
                               self._cutie_ms_ema, self._loop_fps_ema)
        self._pump_windows(vis, self.depth_vis)

    def _pump_windows(self, rgb_frame, depth_frame):
        self.window_create()
        if self.show_rgb_win and rgb_frame is not None:
            cv2.imshow(self.rgb_win_name, rgb_frame)
        if self.show_depth_win and depth_frame is not None:
            cv2.imshow(self.depth_win_name, depth_frame)
        if not (self.show_rgb_win or self.show_depth_win):
            return
        key = cv2.waitKey(1) & 0xFF
        if self._display_pending_key is not None:
            key, self._display_pending_key = self._display_pending_key, None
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
            self.active_mask = None
            self.reset_cutie()
            self.publish_result(False)
            rospy.logwarn('[V24 T HOLD] 視覺追蹤已暫停。')

    # ==================== 主迴圈 ====================

    @staticmethod
    def _latest_pair(rgbs, depths, last_rgb, last_depth, ros_now, wall_now, max_age, max_wall, max_skew):
        # 每個 RGB 與 Depth 只消費一次；使用原始時間戳，優先最新同步對。
        def valid(p, last):
            return p[1] > last and 0.0 <= ros_now - p[1] <= max_age and 0.0 <= wall_now - p[2] <= max_wall
        pairs = [(r, d) for r in rgbs if valid(r, last_rgb)
                 for d in depths if valid(d, last_depth)
                 and abs(r[1] - d[1]) <= max_skew
                 and r[0].shape[:2] == d[0].shape]
        if not pairs:
            return None
        return max(pairs, key=lambda pair: (min(pair[0][1], pair[1][1]), -abs(pair[0][1]-pair[1][1])))

    def snapshot(self):
        with self.data_lock:
            if not self._rgb_recent or not self._depth_recent or self.K is None:
                self._snapshot_reason = 'missing RGB/depth/intrinsics'
                return None
            rgbs, depths = tuple(self._rgb_recent), tuple(self._depth_recent)
            K = self.K.copy()
        now, ros_now = time.monotonic(), rospy.Time.now().to_sec()
        # 預留 0.15 秒推論與傳輸時間，PBVS 的 0.8 秒上限不變。
        pair = self._latest_pair(rgbs, depths, self._last_rgb_used, self._last_depth_used,
                                 ros_now, now, 0.65, self.sensor_timeout, self.max_pair_dt)
        if pair is None:
            latest_r, latest_d = rgbs[-1], depths[-1]
            if (max(now-latest_r[2], now-latest_d[2]) > self.sensor_timeout or
                    max(ros_now-latest_r[1], ros_now-latest_d[1]) > 0.8):
                self._snapshot_reason = 'sensor stale'
            else:
                self._snapshot_reason = ('no new pair' if latest_r[1] <= self._last_rgb_used or latest_d[1] <= self._last_depth_used else 'pair skew')
                rospy.logwarn_throttle(1.0, '[V26 RGBD PAIR] no fresh unused pair; rgb age=%.3fs depth age=%.3fs skew=%.3fs',
                                       ros_now-latest_r[1], ros_now-latest_d[1], abs(latest_r[1]-latest_d[1]))
            return None
        (rgb, rs, rw, frame), (depth, ds, dw) = pair
        if frame and frame != self.camera_tf:
            self._snapshot_reason = 'camera frame mismatch'
            return None
        self._snapshot_reason = 'OK'
        self._last_rgb_used, self._last_depth_used = rs, ds
        return rgb.copy(), depth.copy(), K, (min(rs, ds), min(rw, dw))

    def _defer_pair_gap(self):
        # RGB/Depth callback 的短暫錯位並不等於已觀測到目標失效。
        # 只等待仍有效的上一筆真實量測自然逾時；不重發舊 pose/TF、
        # 不刷新時戳、不容許真正追蹤失敗或感測器逾時繼續控制。
        record = self._last_close_valid
        if (self._snapshot_reason not in ('pair skew', 'no new pair') or record is None or
                not self.allowed or self.manual_hold or not self.pbvs_locked or
                self.miss_count != 0 or not self.output_ready()):
            return False
        stamp, wall = record
        return (0.0 <= time.monotonic() - wall <= self.sensor_timeout and
                0.0 <= rospy.Time.now().to_sec() - stamp <= self.sensor_timeout)

    def spin(self):
        rate = rospy.Rate(30)
        try:
            while not rospy.is_shutdown():
                self.handle_commands()
                pkt = self.snapshot()
                if not self.allowed:
                    self.publish_result(False, 'PAUSED')
                elif self.manual_hold:
                    self.publish_result(False)
                elif (pkt is None and self._snapshot_reason == 'no new pair' and not self.pbvs_locked
                      and self.output_ready() and self._last_stamp is not None
                      and 0.0 <= time.monotonic() - self._last_stamp[1] <= self.sensor_timeout
                      and 0.0 <= rospy.Time.now().to_sec() - self._last_stamp[0] <= self.sensor_timeout):
                    pass  # No new observation; do not publish or refresh the previous pose.
                elif pkt is None:
                    self.status = 'WAIT: RGB-D ' + self._snapshot_reason
                    if self._defer_pair_gap():
                        rospy.loginfo_throttle(1.0, '[V26 PAIR WAIT] waiting for next synchronized frame; no old pose republished')
                    else:
                        self.publish_result(False)
                elif pkt[3] != self._last_stamp:
                    self.color, self.depth_m, self.K, self._last_stamp = pkt
                    if self.show_depth_win:
                        d8 = np.uint8(np.clip(self.depth_m * 1000.0 / self.max_depth_mm, 0, 1) * 255)
                        self.depth_vis = cv2.applyColorMap(255 - d8 if self.invert_colormap else d8, self.colormap_id)

                    started = time.monotonic()
                    if self._last_proc_wall is not None:
                        dt = started - self._last_proc_wall
                        if dt > 1e-4:
                            inst_fps = 1.0 / dt
                            self._loop_fps_ema = inst_fps if self._loop_fps_ema == 0.0 else (0.2 * inst_fps + 0.8 * self._loop_fps_ema)
                    self._last_proc_wall = started

                    try:
                        self.frame_count += 1
                        if self.state == 'SEARCH_FRUIT':
                            self.step_search_fruit()
                        else:
                            self.update_tracking_mask(self.cutie_step())
                            if self.state == 'TRACK_FRUIT' and (self.frame_count == 1 or self.frame_count % self.yolo_every == 0):
                                self.check_frond_occlusion()
                    except Exception as exc:
                        rospy.logerr_throttle(1.0, '[V24 ERROR] %s', exc)
                        self._handle_track_miss('exception')

                    self._last_active_wall = time.monotonic()
                    self.handle_commands()
                    ready = (self.output_ready() and ((time.monotonic() - started) <= self.max_process_sec)
                             and 0.0 <= rospy.Time.now().to_sec() - self._last_stamp[0] <= 0.8)
                    if (ready and self.det_select_mode_current == 'middle' and
                            not self.pbvs_locked and self.miss_count == 0):
                        self.pbvs_locked = True
                        rospy.logwarn('[V26 LOCK] target locked: %s', self.mode)
                    self.publish_result(ready)

                self.draw()
                rate.sleep()
        finally:
            self.publish_result(False, 'PAUSED')
            cv2.destroyAllWindows()



if __name__ == '__main__':
    rospy.init_node('pipeline_tracker', anonymous=False)
    RGBDCutiePipelineTrackerV24().spin()
