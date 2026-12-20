#!/home/user/anaconda3/envs/foundationpose/bin/python3
# -*- coding: utf-8 -*-
"""RGB-D V2.7：YOLO26-seg 提供實例遮罩，Cutie 逐幀追蹤。
沿用 V2.4 的 ROS 介面、切割點、追蹤驗證、PBVS 鎖定及 GUI。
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
from PIL import Image as PILImage, ImageDraw, ImageFont
from sensor_msgs.msg import Image, CameraInfo
from geometry_msgs.msg import Point, Quaternion, Twist
from std_msgs.msg import Bool, String
from cv_bridge import CvBridge
from forklift_msg.msg import Confidence, Detection
from ultralytics import YOLO


class RGBDCutiePipelineTrackerV27:
    def __init__(self):
        self.bridge = CvBridge()
        self.data_lock = threading.RLock()
        self.pending_detection = None
        self.pending_harvest = False
        self.rgb_packet = None
        self.depth_packet = None
        self.K = None
        self.current_twist = Twist()

        self.init_parameter()

        # 尋找粗體 Times New Roman 字體（若未安裝微軟字型，自動退回等寬相容的 Liberation Serif Bold）
        self._font_path = self._find_tnr_bold_font()
        self._font_cache = {}
        if self._font_path:
            rospy.loginfo('[V27 FONT] 使用粗體襯線字型: %s', self._font_path)
        else:
            rospy.logwarn('[V27 FONT] 找不到 Times New Roman Bold 字型，將退回 OpenCV 預設字體。')

        self.tf_broadcaster = tf.TransformBroadcaster()
        self.tf_listener = tf.TransformListener()

        if not torch.cuda.is_available():
            raise RuntimeError('V2.7 的 Cutie 需要 NVIDIA CUDA，請先確認 torch.cuda.is_available()。')
        self.segmenter = self.load_segmenter(self.seg_model)

        # 載入 Cutie
        if self.cutie_path and self.cutie_path not in sys.path:
            sys.path.insert(0, self.cutie_path)
        from cutie.inference.inference_core import InferenceCore
        from cutie.utils.get_default_model import get_default_model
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

        # 效能監控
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

        # V24 ROS 通訊介面
        self.conf_pub = rospy.Publisher(self.state_topic, Confidence, queue_size=1, latch=True)
        self.image_sub = rospy.Subscriber(self.image_topic, Image, self.imageCallback, queue_size=1)
        self.depth_sub = rospy.Subscriber(self.depth_topic, Image, self.depthCallback, queue_size=1)
        self.info_sub = rospy.Subscriber(self.info_topic, CameraInfo, self.infoCallback, queue_size=1)
        self.ready_sub = rospy.Subscriber(self.state_topic + '_detection', Detection,
                                          self.detectionCallback, queue_size=1)
        self.cmd_sub = rospy.Subscriber(self.cmd_vel_topic, Twist, self.cmd_vel_callback, queue_size=1)
        self.done_sub = rospy.Subscriber(self.state_topic + '_harvest_done', Bool,
                                         self.harvestDoneCallback, queue_size=1)
        self.display_stage_sub = rospy.Subscriber(
            self.display_stage_topic, String, self.display_stage_callback, queue_size=10)

        self.window_create()
        rospy.logwarn('[RGBD CUTIE V2.7] 已啟動（YOLO26-seg → Cutie；先確認無遮擋才移動）。')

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

        self.seg_model = gp('seg_model', '') or gp('det_model', '')  # 相容早期 V27 的私有參數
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
        self.foreground_gap = float(gp('policy/min_front_gap_m', 0.012))
        self.min_overlap_pixels = max(5, int(gp('policy/min_overlap_pixels', 20)))
        self.min_front_fraction = float(gp('policy/min_front_fraction', 0.20))
        self.frond_confirm_checks = max(1, int(gp('policy/frond_confirm_checks', 2)))
        self.policy_clear_checks = max(1, int(gp('policy/clear_checks', 2)))

        self.show_rgb_win = bool(gp('show_rgb_window', True))
        self.show_depth_win = bool(gp('show_depth_window', False))
        self.display_conf = float(gp('display/det_conf', 0.45))
        self.display_all = bool(gp('display/show_detections', False))
        self.rgb_win_name = gp('rgb_win_name', 'RGB-Cutie-V27')
        self.depth_win_name = gp('depth_win_name', 'Depth-Cutie-V27')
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
        self.frond_hit_count = 0
        self.clear_count = 0
        self.status = 'SEARCH: ' + reason

        if reason != 'harvest done':
            with self.data_lock:
                if self._display_phase != 'dead_reckoning':
                    self._display_last_depth = None

        self.reset_cutie()
        rospy.loginfo('[V27 RESET] %s', reason)

    def reset_cutie(self):
        if self.cutie_processor is not None:
            self.cutie_processor.clear_memory()
        self.cutie_processor = self.InferenceCore(self.cutie_net, cfg=self.cutie_net.cfg)
        self.cutie_processor.max_internal_size = self.internal_size

    # ==================== 模型載入與推論 ====================

    def load_segmenter(self, model_path):
        path = os.path.expanduser(model_path)
        if not os.path.isfile(path):
            raise FileNotFoundError(f'找不到 YOLO26-seg 權重 {path}，請設定 seg_model:=完整路徑')
        if not path.lower().endswith(('.pt', '.onnx')):
            raise ValueError('seg_model 請指定 YOLO26-seg 的 .pt 或 .onnx')
        if self.cls_fruit == self.cls_frond:
            raise ValueError('cls_fruit 和 cls_frond 必須不同')
        import ultralytics
        rospy.loginfo('[V27] ultralytics=%s model=%s', ultralytics.__version__, path)
        model = YOLO(path, task='segment')
        if model.task != 'segment':
            raise ValueError('權重的任務必須是 segment，請檢查 seg_model')
        dummy = np.zeros((self.det_imgsz, self.det_imgsz, 3), np.uint8)
        warmup = self._predict(model, dummy, self.monitor_conf)
        names = dict(enumerate(warmup.names)) if isinstance(warmup.names, list) else warmup.names
        if self.cls_fruit not in names or self.cls_frond not in names:
            raise ValueError(f'模型類別 {names} 與 cls_fruit / cls_frond 不相符')
        rospy.loginfo('[V27] fruit=%d (%s), frond=%d (%s)', self.cls_fruit,
                      names[self.cls_fruit], self.cls_frond, names[self.cls_frond])
        return model

    def _predict(self, model, image, conf):
        # 要求原圖尺寸，避免直接縮放含 letterbox 補邊的遮罩而偏離深度圖。
        return model.predict(source=image, imgsz=self.det_imgsz, conf=conf,
                             retina_masks=True, device=0, verbose=False)[0]

    def yolo_segment(self, image, conf):
        """回傳同一幀的框、信心值、類別與原圖實例遮罩，共用同一組索引。"""
        result = self._predict(self.segmenter, image, conf)
        h, w = image.shape[:2]
        if result.boxes is None or len(result.boxes) == 0:
            return (np.empty((0, 4), np.float32), np.empty(0, np.float32),
                    np.empty(0, np.int32), np.empty((0, h, w), bool))
        if result.masks is None:
            raise ValueError('有框卻無遮罩，請確認使用 YOLO26-seg 及相容的 ultralytics')
        boxes = result.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = result.boxes.conf.cpu().numpy().astype(np.float32)
        classes = result.boxes.cls.cpu().numpy().astype(np.int32)
        masks = result.masks.data
        if tuple(masks.shape) != (len(boxes), h, w):
            raise ValueError(f'遮罩 {tuple(masks.shape)} 無法對應 {len(boxes)} 個框及原圖 {h}x{w}')
        if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
            raise ValueError('YOLO26-seg 輸出非有限值')
        boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, w)
        boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, h)
        keep = ((boxes[:, 2] - boxes[:, 0] > 2) & (boxes[:, 3] - boxes[:, 1] > 2)
                & np.isin(classes, [self.cls_fruit, self.cls_frond]))
        masks = masks.cpu().numpy()[keep] > 0.5
        return boxes[keep], scores[keep], classes[keep], masks

    @staticmethod
    def instance_mask(mask):
        """沿用 V24 的最大連通區規則，去除與主體分離的小碎片。"""
        count, labels, stats, _ = cv2.connectedComponentsWithStats(
            mask.astype(np.uint8), connectivity=8)
        if count <= 1:
            return None
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        if stats[largest, cv2.CC_STAT_AREA] < 50:
            return None
        return labels == largest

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

    def select_fruit_index(self, indices, boxes, scores, masks):
        # 候選穩定期間仍以 V24 的框 IoU 關聯，遮罩一律取自當前幀。
        if self.candidate_bbox is not None:
            i = max(indices, key=lambda j: self.bbox_iou(boxes[j], self.candidate_bbox))
            if self.bbox_iou(boxes[i], self.candidate_bbox) >= self.assoc_iou:
                return i
        if self.det_select_mode_current == 'score':
            return max(indices, key=lambda i: scores[i])
        if self.det_select_mode_current == 'middle':
            h, w = self.color.shape[:2]
            distances = {}
            for i in indices:
                x1, y1, x2, y2 = boxes[i]
                distances[i] = math.hypot(x1 + x2 - w, y1 + y2 - h) * 0.5
            limit = min(distances.values()) + max(0.0, self.middle_depth_tie_px)
            indices = [i for i in indices if distances[i] <= limit]
        # 只量可見果面，避免把穿過框中央的葉莖深度當成果串深度。
        depths = {i: self.mask_depth_median(masks[i]) for i in indices}
        valid = [i for i in indices if depths[i] is not None]
        if valid:
            return min(valid, key=lambda i: depths[i])
        return max(indices, key=lambda i: scores[i])

    def step_search_fruit(self):
        boxes, scores, classes, masks = self.yolo_segment(self.color, self.det_conf)
        self.last_detections = (boxes, scores, classes)
        indices = [i for i in np.flatnonzero(classes == self.cls_fruit)
                   if np.count_nonzero(masks[i]) >= 50]
        if not indices:
            self.candidate_bbox = None
            self.candidate_count = 0
            self.status = 'SEARCH: no fruit mask'
            return

        i = self.select_fruit_index(indices, boxes, scores, masks)
        bbox, score = boxes[i], float(scores[i])
        same = self.bbox_iou(bbox, self.candidate_bbox) >= self.assoc_iou
        self.candidate_count = (self.candidate_count + 1) if same else 1
        self.candidate_bbox = bbox.copy()
        self.status = f'VERIFY FRUIT {self.candidate_count}/{self.init_det_patience}'
        if self.candidate_count < self.init_det_patience:
            return

        mask = self.instance_mask(masks[i])
        if mask is None:
            self.candidate_bbox = None
            self.candidate_count = 0
            self.status = 'WAIT: invalid fruit mask'
            return
        self._show_segmentation_stage('fruit', bbox)

        self.state = 'TRACK_FRUIT'
        self.mode = 'fruit'
        self.det_score = max(score, self.pbvs_min_score)
        self.good_count = 0
        self.miss_count = 0
        self.frame_count = 0
        self.clear_count = 0
        self.frond_hit_count = 0
        self.update_tracking_mask(self.cutie_step(init_mask=mask))
        rospy.loginfo('[V27] Fruit initialized -> TRACK_FRUIT (score=%.2f)', self.det_score)

    def update_tracking_mask(self, mask):
        """更新 Cutie 遮罩與 3D 切割點；內建單幀容錯緩衝。"""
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

        if self.previous_good_pose is not None:
            pred = self.get_predicted_pos(rospy.Time.now())
            ref = self.previous_good_pose[:3, 3] if pred is None else pred
            if np.linalg.norm(T[:3, 3] - ref) > self.max_jump_m:
                self._handle_track_miss('3D jump')
                return False
            T[:3, 3] = self.ema_alpha * T[:3, 3] + (1.0 - self.ema_alpha) * ref

        self.miss_count = 0
        self.pose = T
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

    def _wait_for_occlusion(self, reason):
        self.clear_count = 0
        self.frond_hit_count = 0
        self.frond_cand_bbox = None
        self.status = 'WAIT: ' + reason
        rospy.logwarn_throttle(1.0, '[V27 OCCLUSION] ' + reason)

    def check_frond_occlusion(self):
        """使用當幀葉莖實例與可見果面鄰域的交集，逐根比較局部深度。"""
        if self.state != 'TRACK_FRUIT' or self.pbvs_locked:
            return
        fruit_z = self.mask_depth_median(self.active_mask)
        if fruit_z is None:
            self._wait_for_occlusion('invalid fruit depth')
            return

        boxes, scores, classes, masks = self.yolo_segment(self.color, self.monitor_conf)
        self.last_detections = (boxes, scores, classes)
        if not len(boxes):
            self._wait_for_occlusion('no target detections')
            return

        near_fruit = cv2.dilate(self.active_mask.astype(np.uint8),
                                np.ones((17, 17), np.uint8)).astype(bool)
        valid_depth = self.valid_depth()
        candidates = []
        uncertain = False
        for i in np.flatnonzero(classes == self.cls_frond):
            # 先確認葉莖與果面鄰域接觸，再用交集深度判斷前後關係。
            x1, y1, x2, y2 = boxes[i]
            region = near_fruit[int(y1):math.ceil(y2), int(x1):math.ceil(x2)]
            if not region.any():
                continue
            mask = self.instance_mask(masks[i])
            if mask is None:
                uncertain = True
                continue
            contact = mask & near_fruit
            if np.count_nonzero(contact) < self.min_overlap_pixels:
                continue
            values = self.depth_m[contact & valid_depth]
            if values.size < self.min_overlap_pixels:
                uncertain = True
                continue
            fraction = float(np.mean(values <= fruit_z - self.foreground_gap))
            if fraction < self.min_front_fraction:
                continue
            if scores[i] < self.pbvs_min_score:
                uncertain = True
                continue
            candidates.append((float(np.median(values)), i, mask, fraction))

        if not candidates:
            if uncertain:
                self._wait_for_occlusion('frond mask, depth or score insufficient')
                return
            self.frond_hit_count = max(0, self.frond_hit_count - 1)
            if self.frond_hit_count == 0:
                self.frond_cand_bbox = None
            self.clear_count = min(self.clear_count + 1, self.policy_clear_checks)
            if self.clear_count < self.policy_clear_checks:
                self.status = f'CHECK CLEAR {self.clear_count}/{self.policy_clear_checks}'
            return

        best_z, i, mask, fraction = min(candidates, key=lambda item: item[0])
        cand_bbox, cand_score = boxes[i], float(scores[i])
        # 累積同根葉莖確認次數
        same_frond = (self.frond_cand_bbox is not None and
                      self.bbox_iou(cand_bbox, self.frond_cand_bbox) >= self.assoc_iou)
        self.frond_hit_count = (self.frond_hit_count + 1) if same_frond else 1
        self.frond_cand_bbox = cand_bbox.copy()
        self.clear_count = 0
        self.status = f'VERIFY FROND {self.frond_hit_count}/{self.frond_confirm_checks}'
        rospy.loginfo('[V27 FROND CHECK] hit=%d/%d contact=%.3fm fruit=%.3fm front=%.2f',
                      self.frond_hit_count, self.frond_confirm_checks, best_z, fruit_z, fraction)

        if self.frond_hit_count >= self.frond_confirm_checks:
            self._switch_to_frond(cand_bbox, mask, cand_score)

    def _switch_to_frond(self, bbox, mask, score):
        self._show_segmentation_stage('frond', bbox)
        self.state = 'TRACK_FROND'
        self.mode = 'frond'
        self.active_mask = self.active_bbox = self.root_pixel = None
        self.det_score = max(score, self.pbvs_min_score)
        self.pose = None
        self.previous_good_pose = None
        self.previous_good_mask = None
        self.last_3d_pos = None
        self.last_3d_time = None
        self.good_count = 0
        self.miss_count = 0
        self.frond_cand_bbox = None
        self.update_tracking_mask(self.cutie_step(init_mask=mask))
        rospy.logwarn('[V27 MODE SWITCH] fruit -> frond (score=%.2f)', self.det_score)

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

    def imageCallback(self, msg):
        try:
            im = self.bridge.imgmsg_to_cv2(msg, 'bgr8')
            with self.data_lock:
                self.rgb_packet = (im, msg.header.stamp.to_sec(), time.monotonic(), msg.header.frame_id)
        except Exception as e:
            rospy.logwarn_throttle(1.0, '[RGB] %s', e)

    def depthCallback(self, msg):
        try:
            d = self.bridge.imgmsg_to_cv2(msg, 'passthrough').astype(np.float32)
            if msg.encoding.upper() in ('16UC1', 'TYPE_16UC1'):
                d *= 0.001
            d = np.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
            with self.data_lock:
                self.depth_packet = (d, msg.header.stamp.to_sec(), time.monotonic())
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
                rospy.logwarn('[V27 LOCK] target locked: %s', self.mode)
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
        rospy.loginfo_throttle(2.0, '[V27] state=%s status=%s ready=%s cutie=%.1fms fps=%.1f',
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
            rospy.logwarn('[V27 T HOLD] 視覺追蹤已暫停。')

    # ==================== 主迴圈 ====================

    def snapshot(self):
        with self.data_lock:
            if self.rgb_packet is None or self.depth_packet is None or self.K is None:
                return None
            rgb, rs, rw, frame = self.rgb_packet
            depth, ds, dw = self.depth_packet
            K = self.K.copy()
        now = time.monotonic()
        if max(now - rw, now - dw) > self.sensor_timeout or rgb.shape[:2] != depth.shape:
            return None
        if frame and frame != self.camera_tf:
            return None
        if abs((rs - ds) if (rs > 0 and ds > 0) else (rw - dw)) > self.max_pair_dt:
            return None
        return rgb.copy(), depth.copy(), K, (rs, rw)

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
                elif pkt is None:
                    self.status = 'WAIT: RGB-D unavailable'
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
                            tracked = self.update_tracking_mask(self.cutie_step())
                            if tracked and (self.frame_count == 1 or self.frame_count % self.yolo_every == 0):
                                self.check_frond_occlusion()
                    except Exception as exc:
                        rospy.logerr_throttle(1.0, '[V27 ERROR] %s', exc)
                        if self.pbvs_locked:
                            self.pose = None
                            self.good_count = 0
                            self.status = 'WAIT: locked inference error'
                        else:
                            self.reset_session('inference error')

                    self._last_active_wall = time.monotonic()
                    self.handle_commands()
                    ready = self.output_ready() and ((time.monotonic() - started) <= self.max_process_sec)
                    self.publish_result(ready)

                self.draw()
                rate.sleep()
        finally:
            self.publish_result(False, 'PAUSED')
            cv2.destroyAllWindows()


if __name__ == '__main__':
    rospy.init_node('pipeline_tracker', anonymous=False)
    RGBDCutiePipelineTrackerV27().spin()
