#!/home/user/anaconda3/envs/foundationpose/bin/python3
# -*- coding: utf-8 -*-
"""RGB-D Cutie V2.5：依附檔回退，只修改單一 ROI 初始化流程。

獨立新檔 pipeline_tracker_rgbd_cutie_v2_compare.py（原 pipeline_tracker_rgbd_cutie_v2.py 保持不動），不需追加任何修正區塊。
YOLO 選定 ROI -> 單次分割 -> Cutie；追蹤監控不重複跑 SAM。
保留附檔的目標排序、邊界判斷門檻與模式選項，不使用後續版本的候選優先排序。
果串分割選項 1~4、葉莖選項 1~4 與既有 PBVS topic/TF 介面保留。
不載入 FoundationPose。t 僅中止視覺追蹤，不是機構急停。
已驗證語法與邏輯；尚未使用使用者的模型權重做 ROS/CUDA 端到端實測。

[COMPARE 版本] 在 ROI 穩定、準備分割的那一刻，同一個 ROI 同時跑 SAM2 與 YOLO-seg，
並排顯示 / 存檔；Cutie 吃哪一個遮罩由 compare/init_source 決定。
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
        # [COMPARE] 比較模式需要 SAM2 與 YOLO-seg 兩個模型都載入。
        if self.cmp_enable:
            if 2 not in self.prompt_models:
                self.prompt_models[2] = SAM(self.sam2_ckpt)
            if self.seg_detector is None:
                self.seg_detector = YOLO(self.seg_model, task='segment')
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
        # CUTIE_V25_SAFE_RESELECT_20261103: 本任務內暫避失敗果串，避免一直重選同一個錯誤 ROI。
        self._policy_reject_bbox = None
        self._policy_reject_until = 0.0
        self._policy_retry_count = 0
        self._policy_exhausted = False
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
        rospy.logwarn('[RGBD CUTIE V2.5 COMPARE] 獨立新版；不可同時啟動舊 tracker（共用 TF 與 FFB_state）。')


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
        self.foreground_gap = float(gp('policy/min_front_gap_m', 0.01))
        self.min_overlap_pixels = max(1, int(gp('policy/min_overlap_pixels', 30)))
        self.min_front_fraction = float(gp('policy/min_front_fraction', 0.5))
        self.leaf_confirm = max(2, int(gp('policy/frond_confirm_checks', 3)))
        self.score_timeout = float(gp('tracking/score_timeout_sec', 2.0))
        self.sensor_timeout = float(gp('tracking/sensor_timeout_sec', 0.6))
        self.max_pair_dt = float(gp('tracking/max_rgb_depth_dt_sec', 0.15))
        self.max_process_sec = float(gp('tracking/max_process_sec', 2.0))
        self.resume_gap = float(gp('tracking/resume_gap_sec', 0.6))
        self.internal_size = int(gp('tracking/cutie_max_internal_size', 640))
        # V2：片段整合。所有深度門檻為公尺，排列比例不依賴影像解析度。
        self.group_depth_tol = float(gp('grouping/depth_tolerance_m', 0.02))
        self.group_max_depth_spread = float(gp('grouping/max_edge_spread_m', 0.08))
        self.group_min_alignment = float(gp('grouping/min_cross_overlap', 0.15))
        self.group_max_gap_ratio = float(gp('grouping/max_gap_ratio', 1.0))
        self.group_min_aspect = float(gp('grouping/min_aspect', 0.25))
        self.group_max_aspect = float(gp('grouping/max_aspect', 1.6))
        self.group_min_area_ratio = float(gp('grouping/min_area_ratio', 0.12))
        self.group_far_gap = float(gp('grouping/far_background_gap_m', 0.08))
        self.group_far_fraction = float(gp('grouping/far_background_fraction', 0.5))
        self.group_leaf_fraction = float(gp('grouping/min_leaf_bridge_fraction', 0.25))
        self.group_min_depth_pixels = max(5, int(gp('grouping/min_depth_pixels', 15)))
        self.group_min_component = max(10, int(gp('grouping/min_component_pixels', 30)))
        self.group_max_parts = max(2, int(gp('grouping/max_parts', 3)))
        self.group_max_candidates = max(2, int(gp('grouping/max_fruit_candidates', 6)))
        self.group_max_leaves = max(1, int(gp('grouping/max_frond_candidates', 3)))
        self.group_confirm = max(2, int(gp('grouping/confirm_checks', 3)))
        self.group_match_coverage = float(gp('grouping/min_track_coverage', 0.7))
        self.policy_clear_checks = max(2, int(gp('policy/clear_checks', 3)))
        # 遮蔽或身分連續無法確認時，不無限卡住同一個果串。
        self.policy_reselect_timeout = max(1.0, float(gp('policy/reselect_timeout_sec', 5.0)))
        self.policy_reselect_cooldown = max(1.0, float(gp('policy/reselect_cooldown_sec', 15.0)))
        self.policy_reselect_max = max(1, int(gp('policy/reselect_max_attempts', 2)))
        self.policy_inset = float(gp('policy/interior_margin_ratio', 0.15))
        self.display_conf = float(gp('display/det_conf', 0.45))
        self.display_all = bool(gp('display/show_detections', False))
        # [COMPARE] 初始遮罩比較（SAM2 vs YOLO-seg）
        self.cmp_enable = bool(gp('compare/enable', True))
        self.cmp_save = bool(gp('compare/save', True))
        self.cmp_show = bool(gp('compare/show_window', True))
        self.cmp_dir = os.path.expanduser(gp('compare/save_dir', '~/init_mask_compare'))
        self.cmp_init_source = str(gp('compare/init_source', 'sam2')).lower()  # 給 Cutie 的來源
        self.cmp_win_name = 'INIT-COMPARE'
        self.cmp_index = 0
        if self.cmp_init_source not in ('sam2', 'yoloseg'):
            raise ValueError('compare/init_source 必須為 sam2 或 yoloseg')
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
        if not (0 < self.group_min_aspect < self.group_max_aspect and self.group_depth_tol > 0
                and self.group_far_gap > 0 and self.group_max_gap_ratio > 0):
            raise ValueError('grouping 深度/比例參數不合法')
        if not all(0 < r <= 1 for r in (self.group_far_fraction, self.group_leaf_fraction,
                self.group_min_alignment, self.group_min_area_ratio, self.group_match_coverage)):
            raise ValueError('grouping 比例必須介於 0 與 1 之間')
        if not 0 <= self.policy_inset < 0.5:
            raise ValueError('interior_margin_ratio 必須介於 0 與 0.5 之間')
        if not (0 < self.ema_alpha <= 1 and self.stem_depth_min < self.stem_depth_max):
            raise ValueError('深度或 EMA 參數不合法')


    def reset_session(self, reason):
        # 只有 PBVS 明確開始新一次搜尋／收割完成時，解除上一輪的排除與重試上限。
        internal_retry = str(reason).startswith('policy auto-reselect')
        deferred = bool(getattr(self, '_deferred_lock', False)) if internal_retry else False
        if not internal_retry:
            self._policy_reject_bbox = None
            self._policy_reject_until = 0.0
            self._policy_retry_count = 0
            self._policy_exhausted = False
        self._base_reset_session(reason)
        if internal_retry:
            self._deferred_lock = deferred
        self.unclassified_occlusion = False
        self.occlusion_reason = 'not checked'
        self.boundary_pending = False
        self._pair_cache = None
        rospy.loginfo('[GROUP V2.5] depth-bridge grouping enabled; unclassified occluders block control')


    def _base_reset_session(self, reason):
        self.mode = 'fruit'
        self.locked = False
        self.manual_hold = False
        self.hold_seen_disabled = False
        self.lock_reference_valid = False
        self._deferred_lock = False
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
        self.pending_group_bbox = self.pending_group_depth = self.pending_group_parts = None
        self.pending_group_count = 0
        self.policy_checked = False
        self.policy_checked_near = False
        self.policy_pending = True
        self.clear_policy_count = 0
        self._policy_wait_since = None
        self._policy_wait_reason = None
        self.target_parts = 1
        self.lost_count = 0
        self.group_notes = []
        self.identity_uncertain = False
        self.expansion_bbox = None
        self.expansion_count = 0
        self.expansion_parts = self.expansion_depth = None
        self.expansion_pending = False
        self.group_debug_lines = []
        self.status = 'SEARCH: ' + reason
        self.reset_trackers()
        rospy.loginfo('[RESET] %s', reason)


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
            if self.snapshot() is not None and self.output_ready():
                self.lock_reference_valid = True
                self.locked = True
                self._deferred_lock = False
                self.status = 'LOCKED'
                rospy.logwarn('[LOCK] verified target locked: mode=%s', self.mode)
            else:
                # 不在目標無效時永久 LOCKED；仍保持 control_ready=False。
                self.lock_reference_valid = False
                self.locked = False
                self._deferred_lock = True
                self.status = 'WAIT LOCK: target not yet verified'
                rospy.logwarn('[LOCK] deferred, target not verified (no control)')
        elif allowed and mode in ('nearest_depth', 'score') and self.locked:
            self.reset_session('PBVS returned to search')
        elif allowed and mode in ('nearest_depth', 'score') and self._deferred_lock:
            self.reset_session('PBVS returned to search after deferred lock')
        elif allowed and mode in ('nearest_depth', 'score') and self._policy_exhausted:
            self.reset_session('PBVS explicit search restart after retry exhaustion')
        if not allowed:
            self._deferred_lock = False
        if allowed and not old_allowed:
            # 長時間暫停（含原 PBVS 車體里程計接近階段）後，舊影像記憶不直接續用。
            if self._last_active_wall is not None and time.monotonic() - self._last_active_wall > self.resume_gap:
                if self.locked:
                    self.lock_reference_valid = False
                    self.status = 'LOCK WAIT: long pause; restart PBVS'
                else:
                    self.reset_session('resume after motion/pause')
                    if mode == 'middle':
                        # 暫停後先重新取得新影像，仍保留 PBVS 的鎖定請求。
                        self._deferred_lock = True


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
        # 每個 YOLO 框只產生它自己的可見片段；在 scene grouping 再合併，
        # 不用一個大矩形強迫 SAM 把中間葉莖也算成果串。
        x1, y1, x2, y2 = self.clip_xyxy(bbox, self.color.shape[1], self.color.shape[0]).astype(int)
        roi = np.zeros(mask.shape, bool)
        roi[y1:y2, x1:x2] = True
        mask = mask.astype(bool) & roi
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
        if n <= 1:
            return None
        if cls == self.cls_bunch:
            keep = np.where(stats[1:, cv2.CC_STAT_AREA] >= self.group_min_component)[0]+1
            mask = np.isin(labels, keep)  # 保留足夠大的多塊可見區域。
        else:
            mask = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
        return mask if int(mask.sum()) >= 50 else None


    def compare_init_masks(self, bbox):
        """同一個 ROI 同時跑 SAM2 與 YOLO-seg，顯示/存檔，並回傳要給 Cutie 的遮罩。"""
        res = {}
        for name, mode in (('SAM2', 2), ('YOLOSEG', 4)):
            t0 = time.monotonic()
            try:
                m = self.segment(bbox, mode, self.cls_bunch)
            except Exception as exc:
                rospy.logwarn('[COMPARE] %s failed: %s', name, exc)
                m = None
            res[name] = dict(mask=m, sec=time.monotonic() - t0,
                             area=0, depth=None, pixel=None, root='no mask')
            if m is not None:
                st = self.depth_stats(m)
                _, pix, reason = self.root_pose(m)
                res[name].update(area=int(m.sum()), root=reason, pixel=pix,
                                 depth=None if st is None else st[0])
        a, b = res['SAM2']['mask'], res['YOLOSEG']['mask']
        iou = 0.0
        if a is not None and b is not None:
            iou = float((a & b).sum() / max(1, (a | b).sum()))
        try:
            panel = self._render_compare(bbox, res, iou)
            if self.cmp_save:
                self._save_compare(bbox, res, iou, panel)
            if self.cmp_show:
                cv2.namedWindow(self.cmp_win_name, cv2.WINDOW_NORMAL)
                cv2.imshow(self.cmp_win_name, panel)
                cv2.waitKey(1)
        except Exception as exc:
            rospy.logwarn('[COMPARE] render/save failed: %s', exc)
        rospy.logwarn('[COMPARE] SAM2 area=%d %.2fs root=%s | YOLOSEG area=%d %.2fs root=%s | IoU=%.3f | -> Cutie uses %s',
                      res['SAM2']['area'], res['SAM2']['sec'], res['SAM2']['root'],
                      res['YOLOSEG']['area'], res['YOLOSEG']['sec'], res['YOLOSEG']['root'],
                      iou, self.cmp_init_source)
        return res['SAM2' if self.cmp_init_source == 'sam2' else 'YOLOSEG']['mask']


    def _render_compare(self, bbox, res, iou):
        """三格並排：SAM2 / YOLO-seg / 差異（綠=共同, 紅=只有SAM2, 藍=只有YOLOseg）。"""
        H, W = self.color.shape[:2]
        x1, y1, x2, y2 = [int(v) for v in bbox]
        mx, my = int((x2 - x1) * 0.25) + 20, int((y2 - y1) * 0.25) + 20
        cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
        cx2, cy2 = min(W, x2 + mx), min(H, y2 + my)
        zeros = np.zeros((H, W), bool)
        a = res['SAM2']['mask'] if res['SAM2']['mask'] is not None else zeros
        b = res['YOLOSEG']['mask'] if res['YOLOSEG']['mask'] is not None else zeros

        def finish(vis, lines):
            self._draw_rect(vis, bbox, color=(0, 255, 0), thick=2)
            vis = vis[cy1:cy2, cx1:cx2]
            s = 480.0 / vis.shape[0]
            vis = cv2.resize(vis, (max(1, int(vis.shape[1] * s)), 480))
            for i, t in enumerate(lines):
                cv2.putText(vis, t, (8, 24 + 24 * i), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (255, 255, 255), 2, cv2.LINE_AA)
            return vis

        panels = []
        for name, m, color in (('SAM2', a, (0, 255, 255)), ('YOLOSEG', b, (255, 0, 255))):
            vis = self._overlay_mask(self.color.copy(), m, 0.5, color)
            r = res[name]
            if r['pixel'] is not None:
                cv2.circle(vis, tuple(int(v) for v in r['pixel']), 6, (0, 0, 255), -1)
            z = 'n/a' if r['depth'] is None else '%.3fm' % r['depth']
            panels.append(finish(vis, ['%s area=%d' % (name, r['area']),
                                       '%.2fs Z=%s' % (r['sec'], z),
                                       'root: ' + r['root']]))
        vis = self.color.copy()
        vis = self._overlay_mask(vis, a & ~b, 0.55, (0, 0, 255))
        vis = self._overlay_mask(vis, b & ~a, 0.55, (255, 0, 0))
        vis = self._overlay_mask(vis, a & b, 0.45, (0, 255, 0))
        panels.append(finish(vis, ['DIFF IoU=%.3f' % iou,
                                   'red=SAM2 only  blue=YOLOseg only',
                                   'green=both']))
        return cv2.hconcat(panels)


    def _save_compare(self, bbox, res, iou, panel):
        self.cmp_index += 1
        stamp = time.strftime('%Y%m%d_%H%M%S')
        d = os.path.join(self.cmp_dir, '%s_%03d' % (stamp, self.cmp_index))
        os.makedirs(d, exist_ok=True)
        cv2.imwrite(os.path.join(d, 'frame.png'), self.color)
        cv2.imwrite(os.path.join(d, 'compare.png'), panel)
        np.save(os.path.join(d, 'depth_m.npy'), self.depth_m)
        for name in ('SAM2', 'YOLOSEG'):
            m = res[name]['mask']
            if m is not None:
                cv2.imwrite(os.path.join(d, name.lower() + '_mask.png'), m.astype(np.uint8) * 255)
        with open(os.path.join(d, 'info.txt'), 'w') as f:
            f.write('bbox_xyxy: %s\nIoU(SAM2,YOLOSEG): %.4f\ncutie_init_source: %s\n'
                    % ([round(float(v), 1) for v in bbox], iou, self.cmp_init_source))
            for name in ('SAM2', 'YOLOSEG'):
                r = res[name]
                f.write('%s: area=%d time=%.3fs depth=%s root=%s pixel=%s\n'
                        % (name, r['area'], r['sec'], r['depth'], r['root'], r['pixel']))
        rospy.loginfo('[COMPARE] saved -> %s', d)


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
        if mask is None or int(mask.sum()) < 50:
            self.pose = None
            self.good_count = 0
            self.lost_count += 1
            self.status = 'WAIT: tracker has no mask'
            return False
        self.lost_count = 0
        if self.previous_good_mask is not None:
            area_ratio = mask.sum()/max(1, self.previous_good_mask.sum())
            bb = self.mask_bbox(mask)
            if (self.mode == 'fruit' and self.target_parts > 1 and
                    area_ratio < self.group_match_coverage):
                self.pose = None
                self.good_count = 0
                self.status = 'WAIT: tracked fruit lost a visible fragment'
                return False
            if not 1/self.max_area_ratio <= area_ratio <= self.max_area_ratio or self.bbox_iou(
                    bb, self.mask_bbox(self.previous_good_mask)) < self.assoc_iou:
                self.pose = None
                self.good_count = 0
                self.status = 'WAIT: mask area/position jump'
                return False
        # 可見區域與可控制切割點分開；無有效 root 時仍可驗證前景遮擋葉莖。
        self.active_mask = mask
        self.active_bbox = self.mask_bbox(mask)
        T, pixel, reason = self.root_pose(mask)
        if T is None:
            self.pose = None
            self.good_count = 0
            self.status = 'WAIT: ' + reason
            return False
        if self.previous_good_pose is not None:
            predicted = self.get_predicted_stem_pos(rospy.Time.now())
            reference = self.previous_good_pose[:3, 3] if predicted is None else predicted
            if np.linalg.norm(T[:3, 3]-reference) > self.max_jump_m:
                self.pose = None
                self.good_count = 0
                self.status = 'WAIT: 3D cut point jump'
                return False
            T[:3, 3] = self.ema_alpha*T[:3, 3] + (1-self.ema_alpha)*reference
        self.pose, self.root_pixel = T, pixel
        self.previous_good_mask = mask.copy()
        self.previous_good_pose = T.copy()
        self.last_stem_3d_pos = T[:3, 3].copy()
        self.last_stem_time = rospy.Time.now()
        self.good_count += 1
        self.status = 'TRACKING' if self.good_count >= self.confirm_frames else 'VERIFYING'
        return True


    def bbox_region(self, bbox):
        mask = np.zeros(self.depth_m.shape, dtype=bool)
        x1, y1, x2, y2 = self.clip_xyxy(bbox, mask.shape[1], mask.shape[0]).astype(int)
        mask[y1:y2, x1:x2] = True
        return mask


    def coarse_leaf_scene(self, dets, reference_mask, reference_bbox):
        """只有 YOLO/深度的粗篩，絕不在此呼叫 SAM。

        這些前景點不是 SAM 葉莖分割；只用於候選排序與切換前確認。
        真正切換時另對唯一選中的葉莖做一次 SAM。
        """
        scene = dict(leaves=[], leaf_mask=np.zeros_like(reference_mask), unchecked_leaf_boxes=[])
        stats = self.depth_stats(reference_mask)
        if stats is None:
            return scene
        fruit_z = stats[0]
        boxes, scores, _, _ = dets
        indices = self.leaf_candidate_indices(dets, reference_bbox)
        valid = self.valid_depth()
        for i in indices:
            region = self.bbox_region(boxes[i])
            n = int((region & valid).sum())
            if n < self.min_overlap_pixels or n/max(1, region.sum()) < self.min_depth_fraction:
                scene['unchecked_leaf_boxes'].append(boxes[i].copy())
                continue
            front = region & valid & (self.depth_m < fruit_z-self.foreground_gap)
            if int(front.sum()) < self.min_overlap_pixels:
                continue
            scene['leaves'].append(dict(mask=front, bbox=boxes[i].copy(), score=float(scores[i])))
            scene['leaf_mask'] |= front
        return scene


    def prepare_frond_mask(self, bbox, coarse_mask, score):
        """只對即將切換的唯一葉莖分割一次，再用真實分割遮罩核對遮擋。"""
        mode = 2 if self.stem_pipeline_mode == 4 else self.stem_pipeline_mode
        mask = self.segment(bbox, mode, self.cls_stem)
        if mask is None:
            return None
        scene = dict(leaves=[dict(mask=mask, bbox=bbox, score=float(score))], leaf_mask=mask)
        leaf = self.find_occluding_frond(None, scene)
        return mask if leaf is not None else None


    def search(self):
        dets = self.yolo_det_all(
            self.detector, self.color, self.det_imgsz, self.monitor_conf
        )
        self.last_detections = dets
        boxes, scores, classes, _ = dets

        # 避免將曾因遮蔽／身分無法確認的果串無限重選。
        if self._policy_exhausted:
            self.status = 'WAIT: safe candidate retries exhausted; restart PBVS search'
            return
        bbox = None
        candidates = np.where(
            (classes == self.cls_bunch) & (scores >= self.det_conf)
        )[0]
        if self._policy_reject_bbox is not None:
            if time.monotonic() < self._policy_reject_until:
                candidates = np.array([
                    i for i in candidates
                    if self.bbox_iou(boxes[i], self._policy_reject_bbox) < 0.35
                ], dtype=np.int32)
            else:
                self._policy_reject_bbox = None
                self._policy_reject_until = 0.0
        if self.candidate_bbox is not None and len(candidates):
            rank = [(self.bbox_iou(boxes[i], self.candidate_bbox), int(i))
                    for i in candidates]
            best_iou, best_i = max(rank)
            if best_iou >= self.assoc_iou:
                bbox = boxes[best_i]
        if bbox is None and len(candidates):
            bbox, _ = self.select_yolo_bbox(
                boxes[candidates], scores[candidates], classes[candidates],
                self.color.shape, self.cls_bunch,
                self.det_select_mode_current, self.det_conf
            )
        if bbox is None:
            self.leaf_count, self.leaf_bbox = 0, None
            self.candidate_bbox = None
            self.candidate_count = 0
            self.status = ('WAIT: rejected fruit on cooldown; no safe alternate'
                           if self._policy_reject_bbox is not None
                           else 'SEARCH: no fruit')
            return

        same = self.bbox_iou(bbox, self.candidate_bbox) >= self.assoc_iou
        if not same:
            self.leaf_count, self.leaf_bbox = 0, None
        self.candidate_count = self.candidate_count+1 if same else 1
        self.candidate_bbox = bbox.copy()
        self.status = 'VERIFY ROI %d/%d' % (
            self.candidate_count, self.init_det_patience
        )
        if self.candidate_count < self.init_det_patience:
            return

        # 只有唯一選中的 ROI 穩定後才呼叫一次 SAM；不對全場景反覆分割。
        started = time.monotonic()
        if self.cmp_enable:
            # [COMPARE] 同一個 ROI 兩個分割都跑，回傳 cmp_init_source 指定的那個給 Cutie。
            mask = self.compare_init_masks(bbox)
        else:
            mask = self.segment(bbox, self.bunch_pipeline_mode, self.cls_bunch)
        if mask is None:
            self.candidate_count = 0
            self.status = 'WAIT: selected fruit segmentation failed; verify ROI again'
            return
        self.target_parts = 1
        self.identity_uncertain = self.unclassified_occlusion = False
        self.policy_checked = self.policy_checked_near = False
        self.policy_pending = True
        self.clear_policy_count = self.leaf_count = 0
        self.leaf_bbox = None
        idx = self.match_detection(dets, bbox, self.cls_bunch)
        self.det_score = None if idx is None else float(scores[idx])
        self.score_wall = time.monotonic()
        self.good_count = 0
        self.accept_mask(self.init_tracker(mask))
        rospy.loginfo('[INIT ROI] selected fruit segmented once -> Cutie; %.3fs',
                      time.monotonic()-started)
        self.monitor(dets)


    @staticmethod
    def dilate_binary(mask, radius):
        """方形鄰域膨脹；只用 NumPy，避免新增套件與填補遮住的果面。"""
        radius = max(0, int(radius))
        if radius == 0:
            return mask.copy()
        k = radius*2+1
        padded = np.pad(mask.astype(np.uint8), radius)
        sums = np.pad(padded, ((1, 0), (1, 0))).cumsum(0, dtype=np.int64).cumsum(1)
        return (sums[k:, k:] - sums[:-k, k:] - sums[k:, :-k] + sums[:-k, :-k]) > 0


    def boundary_radius(self, bbox):
        # 依可見果面大小調整，限制在 3~18 pixels；不增加 launch 必填參數。
        return int(np.clip(round(0.10*min(bbox[2]-bbox[0], bbox[3]-bbox[1])), 3, 18))


    def boundary_evidence(self, visible, candidate, radius):
        """比較同列/同欄、接觸邊界兩側的局部深度。

        verified 仍是操作用的遮擋線索，不是還原隱藏果形或量測遮蔽率。
        深度不足或前後不明回傳 suspect；有充分較遠證據才回傳 clear。
        """
        # 只計算目標附近，避免每根葉莖重複處理整張深度圖。
        bbox = self.mask_bbox(visible)
        x1, y1, x2, y2 = self.clip_xyxy(
            bbox+np.array([-radius, -radius, radius, radius]),
            visible.shape[1], visible.shape[0]).astype(int)
        visible = visible[y1:y2, x1:x2]
        candidate = candidate[y1:y2, x1:x2]
        depth = self.depth_m[y1:y2, x1:x2]
        ring = self.dilate_binary(visible, radius) & ~visible
        contact = candidate & ring
        count = int(contact.sum())
        if count < self.min_overlap_pixels:
            return 'none', count, 0.0
        yy, xx = np.where(contact)
        bbox = self.mask_bbox(visible)
        min_span = max(6, int(0.20*max(bbox[2]-bbox[0], bbox[3]-bbox[1])))
        if max(int(np.ptp(xx))+1, int(np.ptp(yy))+1) < min_span:
            return 'none', count, 0.0
        valid = self.valid_depth()[y1:y2, x1:x2]
        if (contact & valid).sum()/count < self.min_depth_fraction:
            return 'suspect', count, 0.0
        inner = visible & self.dilate_binary(contact, radius) & valid
        # 按接觸帶的長軸選擇掃描列，避免將斜角果面與遠處果面比較。
        row_axis = np.ptp(yy) >= np.ptp(xx)
        a = inner if row_axis else inner.T
        b = (contact & valid) if row_axis else (contact & valid).T
        z = depth if row_axis else depth.T
        measured_rows, front_rows, behind_rows = [], [], []
        front_pixels = 0
        for row in np.flatnonzero(b.any(axis=1)):
            za, zb = z[row, a[row]], z[row, b[row]]
            if za.size < 2 or zb.size < 2:
                continue
            gap = float(np.median(za)-np.median(zb))
            measured_rows.append(row)
            if gap >= self.foreground_gap:
                front_rows.append(row)
                front_pixels += int(zb.size)
            elif gap <= -self.foreground_gap:
                behind_rows.append(row)
        if len(measured_rows) < 3:
            return 'suspect', count, 0.0
        support = len(front_rows)/len(measured_rows)
        if (front_pixels >= self.min_overlap_pixels and support >= 0.60
                and len(front_rows) >= max(3, min_span//2)
                and front_rows[-1]-front_rows[0]+1 >= min_span
                and len(front_rows)/(front_rows[-1]-front_rows[0]+1) >= 0.5):
            return 'verified', front_pixels, support
        if len(behind_rows)/len(measured_rows) >= 0.75:
            return 'clear', count, support
        return 'suspect', count, support


    def find_occluding_frond(self, dets, scene=None, reference_mask=None, reference_bbox=None):
        reference_mask = self.active_mask if reference_mask is None else reference_mask
        reference_bbox = self.active_bbox if reference_bbox is None else reference_bbox
        self.boundary_pending = False
        self.occlusion_reason = 'no fruit reference'
        if reference_mask is None or reference_bbox is None:
            return None
        valid = self.valid_depth()
        scene = scene if scene is not None else self.build_scene(dets, self.monitor_conf)
        leaf_union = scene.get('leaf_mask', np.zeros_like(reference_mask))
        visible = reference_mask & ~leaf_union
        stats = self.depth_stats(visible)
        if stats is None:
            self.boundary_pending = True
            self.occlusion_reason = 'visible fruit depth invalid'
            return None
        fruit_z = stats[0]
        x1, y1, x2, y2 = self.clip_xyxy(reference_bbox, self.depth_m.shape[1], self.depth_m.shape[0]).astype(int)
        roi = np.zeros(self.depth_m.shape, bool)
        roi[y1:y2, x1:x2] = True
        radius = self.boundary_radius(self.mask_bbox(visible))
        best = None
        self.occlusion_reason = 'no overlapping or boundary frond detected'
        for leaf in scene.get('leaves', []):
            mask = leaf['mask']
            overlap = mask & roi
            ov = overlap & valid
            n = int(ov.sum())
            front = ov & (self.depth_m < fruit_z-self.foreground_gap)
            frac = float(front.sum()/max(1, n))
            yy, xx = np.where(front)
            w, h = max(1, x2-x1), max(1, y2-y1)
            interior = ((xx >= x1+self.policy_inset*w) & (xx < x2-self.policy_inset*w) &
                        (yy >= y1+self.policy_inset*h) & (yy < y2-self.policy_inset*h))
            interior_ok = (n >= self.min_overlap_pixels
                           and n/max(1, overlap.sum()) >= self.min_depth_fraction
                           and front.sum() >= self.min_overlap_pixels
                           and frac >= self.min_front_fraction
                           and interior.sum() >= self.min_overlap_pixels)
            state, boundary_n, boundary_frac = self.boundary_evidence(visible, mask, radius)
            if interior_ok or state == 'verified':
                rank = (int(front.sum()) if interior_ok else boundary_n,
                        frac if interior_ok else boundary_frac, leaf['score'])
                if best is None or rank > best[0]:
                    best = (rank, leaf['bbox'], mask, leaf['score'])
            elif state == 'suspect':
                self.boundary_pending = True
                self.occlusion_reason = 'boundary frond: depth ambiguous or unavailable'
            elif overlap.sum() >= self.min_overlap_pixels and (
                    n/max(1, overlap.sum()) < self.min_depth_fraction
                    or (front.sum() >= self.min_overlap_pixels and state != 'clear')):
                self.boundary_pending = True
                self.occlusion_reason = 'overlapping frond needs further depth confirmation'

        # YOLO 漏檢葉莖時，明顯的較近邊界物體只能暫停控制，不能自動指定為葉莖。
        unknown_front = valid & ~leaf_union & ~reference_mask & (self.depth_m < fruit_z-self.foreground_gap)
        unknown_state, _, _ = self.boundary_evidence(visible, unknown_front, radius)
        if unknown_state == 'verified':
            self.boundary_pending = True
            self.occlusion_reason = 'unclassified foreground at fruit boundary'
        if best is not None:
            self.occlusion_reason = 'foreground frond verified (interior or boundary)'
        return best


    def confirm_occluding_frond(self, leaf):
        """累積同一根遮擋葉莖的確認次數；可在果串尚未合併時呼叫。"""
        if self.locked or self.mode != 'fruit':
            return False
        self.clear_policy_count = 0
        self.policy_pending = True
        _, bbox, mask, score = leaf
        self.leaf_count = self.leaf_count+1 if self.bbox_iou(bbox, self.leaf_bbox) >= self.assoc_iou else 1
        self.leaf_bbox = bbox.copy()
        self.status = 'VERIFY OCCLUDING FROND %d/%d' % (self.leaf_count, self.leaf_confirm)
        if self.leaf_count < self.leaf_confirm:
            return False
        # 確認要切換時，才對唯一選中的葉莖做一次分割；成功後交給 Cutie。
        mask = self.prepare_frond_mask(bbox, mask, score)
        if mask is None:
            self.leaf_count = 0
            self.boundary_pending = True
            self.policy_pending = True
            self.status = 'WAIT: selected frond segmentation did not verify occlusion'
            return False
        self.mode = 'frond'
        self.last_stem_3d_pos = self.last_stem_time = None
        self.pose = self.previous_good_pose = self.previous_good_mask = None
        self.active_mask = self.active_bbox = None
        self.good_count = 0
        self.lost_count = 0
        self.target_parts = 1
        self.identity_uncertain = False
        self.unclassified_occlusion = False
        self.boundary_pending = False
        self.expansion_pending = False
        self.expansion_count = 0
        self.det_score, self.score_wall = score, time.monotonic()
        self.accept_mask(self.init_tracker(mask))
        rospy.logwarn('[MODE V2.5] fruit -> frond: foreground verified; cut-point validity checked separately')
        return True


    def leaf_candidate_indices(self, dets, reference_bbox=None):
        """先過濾與目標有交集的框，再取候選上限，避免無關葉莖佔滿名額。"""
        boxes, scores, classes, _ = dets
        indices = list(np.where((classes == self.cls_stem) & (scores >= self.det_conf))[0])
        if reference_bbox is not None:
            r = self.boundary_radius(reference_bbox)
            expanded = np.asarray(reference_bbox, dtype=float)+np.array([-r, -r, r, r])
            indices = [i for i in indices if self.bbox_iou(boxes[i], expanded) > 0]
        return sorted(indices, key=lambda i: float(scores[i]), reverse=True)[:self.group_max_leaves]


    def monitor(self, dets=None, scene=None):
        started = time.monotonic()
        if dets is None:
            dets = self.yolo_det_all(
                self.detector, self.color, self.det_imgsz, self.monitor_conf
            )
        if self.mode == 'fruit' and scene is None:
            scene = self._tracking_scene(dets)

        self.unclassified_occlusion = False
        if self.mode == 'fruit' and scene is not None:
            group = self.match_group(scene['groups'])
            if group is not None:
                self.unclassified_occlusion = bool(group.get('depth_only', False))

        self._base_monitor(dets, scene)
        if self.mode == 'frond':
            self.unclassified_occlusion = False
        elif self.unclassified_occlusion or self.target_parts > 1:
            # 多片段合併本來就是依前景遮擋證據建立；
            # 葉莖暫時沒被找回，不能直接當成「沒有遮擋」授權切果串。
            self.policy_pending = True
            if self.leaf_count == 0 and not getattr(self, 'boundary_pending', False):
                self.status = 'WAIT: known occluder; ' + getattr(self, 'occlusion_reason', 'frond target not yet verified')

        elapsed = time.monotonic()-started
        if elapsed > self.max_process_sec:
            rospy.logwarn_throttle(
                2.0, '[GROUP V2.5] monitor %.2fs exceeds max_process_sec=%.2f; result will remain invalid',
                elapsed, self.max_process_sec
            )


    def _policy_reselect_if_stuck(self):
        # 只在「尚未 LOCKED 的果串搜尋」自動重選。
        # LOCKED 或 frond 階段不可偷偷更換切割物件，必須由 PBVS 重新開始搜尋。
        if not self.allowed or self.locked or self.mode != 'fruit' or self.active_mask is None:
            self._policy_wait_since = None
            self._policy_wait_reason = None
            return False

        if self.output_ready():
            self._policy_wait_since = None
            self._policy_wait_reason = None
            return False

        if self.boundary_pending:
            reason = 'boundary / foreground ambiguous'
        elif self.identity_uncertain or self.unclassified_occlusion:
            reason = 'fruit group identity uncertain'
        elif self.det_score is None:
            reason = 'fruit YOLO identity missing'
        elif self.policy_pending:
            reason = 'fruit occlusion / confidence pending'
        else:
            self._policy_wait_since = None
            self._policy_wait_reason = None
            return False

        now = time.monotonic()
        if self._policy_wait_since is None:
            self._policy_wait_since = now
        self._policy_wait_reason = reason
        if now - self._policy_wait_since < self.policy_reselect_timeout:
            return False

        # 排除當初 YOLO 選中的完整 ROI，而不是 Cutie 只剩下的小遮罩框。
        rejected = (self.candidate_bbox.copy() if self.candidate_bbox is not None
                    else (self.active_bbox.copy() if self.active_bbox is not None else None))
        self._policy_retry_count += 1
        if rejected is not None:
            self._policy_reject_bbox = rejected
            self._policy_reject_until = now + self.policy_reselect_cooldown
        exhausted = self._policy_retry_count >= self.policy_reselect_max
        self._policy_exhausted = exhausted
        rospy.logwarn(
            '[POLICY RESELECT] %s held >=%.1fs; retry %d/%d; locked=False; '
            'old target invalid; %s',
            reason, self.policy_reselect_timeout,
            self._policy_retry_count, self.policy_reselect_max,
            'manual PBVS search restart required' if exhausted else 'search alternate ROI'
        )
        self.reset_session('policy auto-reselect: ' + reason)
        self.status = ('WAIT: no safe candidate; restart PBVS search'
                       if exhausted else 'RESELECT: old fruit identity/occlusion invalid')
        return True


    def output_ready(self):
        return (
            not getattr(self, 'unclassified_occlusion', False)
            and self._base_output_ready()
        )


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
        # PBVS 暫停追蹤/盲伸期間仍顯示最新 RGB，但不更新追蹤、TF 或控制狀態。
        if not self.allowed or self.manual_hold:
            with self.data_lock:
                rgb_packet = self.rgb_packet
                depth_packet = self.depth_packet if self.show_depth_win else None

            now = time.monotonic()
            rgb_fresh = (rgb_packet is not None and
                         now - rgb_packet[2] <= self.sensor_timeout)
            if rgb_fresh:
                preview = rgb_packet[0].copy()
                preview_text = 'LIVE RGB - TRACKING PAUSED'
                text_color = (0, 255, 255)
            else:
                preview = (np.zeros_like(self.color) if self.color is not None
                           else np.zeros((720, 1280, 3), dtype=np.uint8))
                preview_text = 'NO FRESH RGB - CAMERA CHECK'
                text_color = (0, 0, 255)

            cv2.putText(preview, preview_text, (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, text_color, 2)
            cv2.putText(preview, 'VIEW ONLY - NO TRACKING / NOT EMERGENCY STOP',
                        (12, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.57, text_color, 2)

            depth_preview = None
            if depth_packet is not None and now - depth_packet[2] <= self.sensor_timeout:
                depth_m = depth_packet[0]
                normalized = np.clip(depth_m * 1000.0 / self.max_depth_mm, 0, 1)
                depth8 = np.uint8(normalized * 255)
                if self.invert_colormap:
                    depth8 = 255 - depth8
                depth_preview = cv2.applyColorMap(depth8, self.colormap_id)
            self.pump_windows(preview, depth_preview)
            return

        vis = None if self.color is None else self.color.copy()
        if vis is not None:
            # 背景仍觀察低分框；畫面只顯示門檻以上的 detections。
            if self.last_detections is not None and (self.display_all or self.active_mask is None):
                b, s, c, _ = self.last_detections
                keep = s >= self.display_conf
                vis = self.draw_yolo_detections(vis, b[keep], s[keep], c[keep])
            if self.active_mask is not None:
                vis = self._overlay_mask(vis, self.active_mask,
                                          alpha=0.25 if self.mode == 'fruit' else 0.35,
                                          color=(0, 255, 255))
                self._draw_rect(vis, self.active_bbox, color=(0, 255, 0), thick=3,
                                label='TARGET parts=%d' % self.target_parts)
            if self.mode == 'fruit' and self.leaf_bbox is not None:
                self._draw_rect(vis, self.leaf_bbox, color=(0, 165, 255), thick=2, label='VERIFY FROND')
            if self.pose is not None:
                cv2.circle(vis, self.root_pixel, 6, (0, 0, 255), -1)
            score = '--' if self.det_score is None else '%.2f' % self.det_score
            cv2.putText(vis, '%s %s YOLO(min)=%s' % (self.mode.upper(), 'LOCKED' if self.locked else 'SEARCH/TRACK', score),
                        (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
            status = ('WAIT GROUP: ' + self.group_failure_summary()) if self.identity_uncertain else self.status
            if self.mode == 'fruit' and getattr(self, 'boundary_pending', False):
                status = 'WAIT BOUNDARY: ' + self.occlusion_reason
            if self.expansion_pending:
                status = 'VERIFY GROUP EXPANSION %d/%d' % (self.expansion_count, self.group_confirm)
            cv2.putText(vis, status, (10, 53), cv2.FONT_HERSHEY_SIMPLEX, 0.53, (0, 0, 255), 2)
            if self.pose is not None:
                xyz = self.pose[:3, 3]
                cv2.putText(vis, 'Z=%.3fm range=%.3fm control_ready=%s' % (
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
                            if (not self.locked and self.lost_count >= 10 and
                                    self.mode == 'fruit'):
                                self.reset_session('unlocked tracking failure')
                        # 反覆無法確認時撤回舊目標，不允許直接切割。
                        self._policy_reselect_if_stuck()
                        ready = self.output_ready()
                        if (ready and self.allowed and not self.locked
                                and self._deferred_lock):
                            # 只在最新影像+身分/深度/遮蔽驗證成功後才回應 PBVS 的鎖定請求。
                            self.locked = True
                            self.lock_reference_valid = True
                            self._deferred_lock = False
                            self.status = 'LOCKED'
                            rospy.logwarn('[LOCK] deferred lock completed on verified target: %s',
                                          self.mode)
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


    def valid_depth(self):
        return (np.isfinite(self.depth_m) & (self.depth_m > self.stem_depth_min) &
                (self.depth_m < self.stem_depth_max))


    def depth_stats(self, mask):
        total = int(mask.sum())
        values = self.depth_m[mask & self.valid_depth()]
        if values.size < self.group_min_depth_pixels or values.size/max(1, total) < self.min_depth_fraction:
            return None
        return float(np.median(values)), float(np.percentile(values, 90)-np.percentile(values, 10))


    def facing_depth(self, mask, axis, positive):
        """僅取朝向另一片果面的邊緣 30%，避免整框背景或果面另一端支配深度。"""
        yy, xx = np.where(mask)
        coord = xx if axis == 0 else yy
        if not len(coord):
            return None
        edge = coord >= np.percentile(coord, 70) if positive else coord <= np.percentile(coord, 30)
        region = np.zeros(mask.shape, bool)
        region[yy[edge], xx[edge]] = True
        return self.depth_stats(region)


    def _pair_evidence_impl(self, a, b, leaf_mask):
        """同時檢查左右與上下排列，避免斜向遮擋只選錯一個軸。"""
        results = [self._check_pair_axis(a, b, leaf_mask, axis) for axis in (0, 1)]
        self._pair_axis_logs = [result[3] for result in results]
        for ok, reason, stage, note in results:
            if reason == 'far background between fragments':
                return False, reason
        for ok, reason, stage, note in results:
            if ok:
                return True, reason
        _, reason, _, _ = max(results, key=lambda result: result[2])
        return False, reason


    def build_scene(self, dets, threshold):
        # 只在同一幀內快取配對，不能跨幀沿用深度結果。
        self._pair_cache = {}
        try:
            return self._base_build_scene(dets, threshold)
        finally:
            self._pair_cache = None


    def group_atoms(self, atoms, leaf_mask):
        groups = self._base_group_atoms(atoms, leaf_mask)
        for group in groups:
            members = group['members']
            if len(members) >= 2:
                # 組內每對已通過 complete-link 驗證。
                # 與其他果串缺乏合併證據，不應否決這個已通過的群組。
                group['uncertain'] = False
            group['depth_only'] = any(
                self.pair_evidence(members[i]['mask'], members[j]['mask'], leaf_mask)[1]
                == 'coherent foreground bridge (depth only)'
                for i in range(len(members))
                for j in range(i+1, len(members))
            )
        return groups


    def choose_group(self, groups):
        if not groups:
            return None
        if self.det_select_mode_current == 'score':
            return max(groups, key=lambda g: g['score'])
        if self.det_select_mode_current == 'nearest_depth':
            return min(groups, key=lambda g: g['depth'])
        center = np.array(self.color.shape[1::-1])*0.5
        contains = [g for g in groups if np.all(g['bbox'][:2] <= center) and np.all(center <= g['bbox'][2:])]
        if contains:
            return min(contains, key=lambda g: g['depth'])
        return min(groups, key=lambda g: np.linalg.norm((g['bbox'][:2]+g['bbox'][2:])*0.5-center))


    def match_group(self, groups):
        if self.active_mask is None:
            return None
        ranks = []
        for g in groups:
            inter = int((g['mask'] & self.active_mask).sum())
            union = int((g['mask'] | self.active_mask).sum())
            score = inter/max(1, union)
            if score >= self.assoc_iou:
                ranks.append((score, g))
        ranks.sort(key=lambda x: x[0], reverse=True)
        if not ranks or (len(ranks) > 1 and ranks[0][0]-ranks[1][0] < 0.10):
            return None
        # 不讓一個殘片或相鄰顆取代之前多區域的整體身分。
        g = ranks[0][1]
        coverage = (g['mask'] & self.active_mask).sum()/max(1, self.active_mask.sum())
        reverse_coverage = (g['mask'] & self.active_mask).sum()/max(1, g['mask'].sum())
        return g if min(coverage, reverse_coverage) >= self.group_match_coverage else None


    def group_failure_summary(self):
        # 這是本幀 scene 的未通過項目，並不保證每項都是當前目標的拒絕原因。
        reasons = list(dict.fromkeys(getattr(self, 'group_notes', [])))
        return ' / '.join(reasons[:2]) if reasons else 'insufficient grouping evidence'


    def pair_evidence(self, a, b, leaf_mask):
        cache = getattr(self, '_pair_cache', None)
        key = tuple(sorted((id(a), id(b))))
        if cache is not None and key in cache:
            return cache[key]
        ok, reason = self._pair_evidence_impl(a, b, leaf_mask)
        if not hasattr(self, 'group_debug_lines'):
            self.group_debug_lines = []
        ba, bb = self.mask_bbox(a), self.mask_bbox(b)
        if ba is not None and bb is not None:
            for note in self._pair_axis_logs:
                if len(self.group_debug_lines) < 40:
                    self.group_debug_lines.append('%s %s->%s %s' % (
                        'OK' if ok else 'NO', ba.astype(int).tolist(), bb.astype(int).tolist(), note))
        if cache is not None:
            cache[key] = (ok, reason)
        return ok, reason


    def consider_expansion(self, groups):
        """只有未鎖定階段、同一已驗證群組連續出現，才重建 Cutie 的整體遮罩。"""
        self.expansion_pending = False
        if self.locked or self.mode != 'fruit' or self.active_mask is None:
            self.expansion_count = 0
            self.expansion_bbox = None
            return False
        old = self.active_mask
        stats = self.depth_stats(old)
        if stats is None:
            self.expansion_count = 0
            self.expansion_bbox = None
            return False
        candidates = []
        for g in groups:
            if g['uncertain'] or g['parts'] < 2:
                continue
            inter = int((g['mask'] & old).sum())
            coverage = inter/max(1, int(old.sum()))
            ratio = g['mask'].sum()/max(1, int(old.sum()))
            # 不是任意外擴：需包住原目標、深度相近，而且群組本身已經通過葉莖橋接檢查。
            if (coverage >= self.group_match_coverage and 1.15 <= ratio <= self.group_max_parts+0.5
                    and abs(g['depth']-stats[0]) <= self.group_depth_tol):
                candidates.append(g)
        if len(candidates) != 1:
            self.expansion_count = 0
            self.expansion_bbox = None
            return False
        g = candidates[0]
        same = (self.bbox_iou(g['bbox'], self.expansion_bbox) >= self.group_match_coverage
                and g['parts'] == getattr(self, 'expansion_parts', None)
                and getattr(self, 'expansion_depth', None) is not None
                and abs(g['depth']-self.expansion_depth) <= self.group_depth_tol)
        self.expansion_count = self.expansion_count+1 if same else 1
        self.expansion_bbox = g['bbox'].copy()
        self.expansion_parts, self.expansion_depth = g['parts'], g['depth']
        self.expansion_pending = True
        if self.expansion_count < self.group_confirm:
            return False
        self.target_parts = g['parts']
        self.identity_uncertain = False
        self.pose = self.previous_good_pose = self.previous_good_mask = None
        self.last_stem_3d_pos = self.last_stem_time = None
        self.good_count = 0
        self.policy_checked = self.policy_checked_near = False
        self.policy_pending = True
        self.clear_policy_count = self.leaf_count = 0
        self.leaf_bbox = None
        self.expansion_pending = False
        self.expansion_count = 0
        self.expansion_bbox = None
        self.accept_mask(self.init_tracker(g['mask']))
        rospy.logwarn('[GROUP V2.5] verified expansion -> reinitialize Cutie with %d visible parts', g['parts'])
        return True


    def _check_pair_axis(self, a, b, leaf_mask, axis):
        ba, bb = self.mask_bbox(a), self.mask_bbox(b)
        name = 'LR' if axis == 0 else 'UD'
        metrics = name

        def result(ok, reason, stage):
            return ok, reason, stage, metrics + ': ' + reason

        if ba is None or bb is None:
            return result(False, 'empty component', 0)
        ca, cb = (ba[:2]+ba[2:])*0.5, (bb[:2]+bb[2:])*0.5
        if ca[axis] > cb[axis]:
            a, b, ba, bb = b, a, bb, ba
        cross = 1-axis
        sa, sb = ba[2:]-ba[:2], bb[2:]-bb[:2]
        lo = max(ba[cross], bb[cross])
        hi = min(ba[cross+2], bb[cross+2])
        overlap = max(0., hi-lo)/max(1., min(sa[cross], sb[cross]))
        metrics += ' overlap=%.3f(min %.3f)' % (overlap, self.group_min_alignment)
        if overlap < self.group_min_alignment:
            return result(False, 'poor alignment', 1)
        max_gap = self.group_max_gap_ratio*max(sa[axis], sb[axis])
        if max(0., bb[axis]-ba[axis+2]) > max_gap:
            return result(False, 'gap too wide', 2)
        box = np.r_[np.minimum(ba[:2], bb[:2]), np.maximum(ba[2:], bb[2:])]
        w, h = box[2:]-box[:2]
        if not self.group_min_aspect <= w/max(h, 1.) <= self.group_max_aspect:
            return result(False, 'merged shape implausible', 3)
        if min(a.sum(), b.sum())/max(1, max(a.sum(), b.sum())) < self.group_min_area_ratio:
            return result(False, 'fragment sizes too different', 4)

        # 每列/每行找真正相向的遮罩邊界，沿斜向葉莖形成檢查帶。
        # 不再只取兩個 bbox 之間的一條固定矩形。
        aa, ab = (a, b) if axis == 0 else (a.T, b.T)
        bridge_t = np.zeros(aa.shape, bool)
        edge_a_t = np.zeros(aa.shape, bool)
        edge_b_t = np.zeros(aa.shape, bool)
        rows = 0
        for k in range(int(lo), int(hi)):
            ia, ib = np.flatnonzero(aa[k]), np.flatnonzero(ab[k])
            if ia.size == 0 or ib.size == 0:
                continue
            pa, pb = int(ia[-1]), int(ib[0])
            gap = pb-pa-1
            if gap < 1 or gap > max_gap:
                continue
            bridge_t[k, pa+1:pb] = True
            edge_a_t[k, ia[-3:]] = True
            edge_b_t[k, ib[:3]] = True
            rows += 1
        if rows < 3:
            return result(False, 'bridge depth unknown', 5)
        bridge = bridge_t if axis == 0 else bridge_t.T
        edge_a = edge_a_t if axis == 0 else edge_a_t.T
        edge_b = edge_b_t if axis == 0 else edge_b_t.T
        da, db = self.depth_stats(edge_a), self.depth_stats(edge_b)
        if da is None or db is None:
            return result(False, 'edge depth insufficient', 6)
        metrics += ' edge_dZ=%.0fmm(max %.0fmm)' % (
            abs(da[0]-db[0])*1000, self.group_depth_tol*1000)
        if max(da[1], db[1]) > self.group_max_depth_spread:
            return result(False, 'edge depth mixed', 7)
        if abs(da[0]-db[0]) > self.group_depth_tol:
            return result(False, 'fruit surface depth differs', 8)
        valid = bridge & self.valid_depth()
        nv, total = int(valid.sum()), int(bridge.sum())
        metrics += ' valid=%d/%d' % (nv, total)
        if nv < self.group_min_depth_pixels or nv/max(1, total) < self.min_depth_fraction:
            return result(False, 'bridge depth unknown', 9)
        far = valid & (self.depth_m > max(da[0], db[0])+self.group_far_gap)
        metrics += ' far=%.2f' % (far.sum()/nv)
        if far.sum()/nv >= self.group_far_fraction:
            return result(False, 'far background between fragments', 10)
        surface_a, surface_b = self.depth_stats(a), self.depth_stats(b)
        reference_z = (min(surface_a[0], surface_b[0])
                       if surface_a is not None and surface_b is not None else min(da[0], db[0]))
        foreground = valid & (self.depth_m < reference_z-self.foreground_gap)
        labelled = foreground & leaf_mask
        metrics += ' front=%d/%d labelled=%d' % (foreground.sum(), nv, labelled.sum())
        if labelled.sum() >= self.min_overlap_pixels and labelled.sum()/nv >= self.group_leaf_fraction:
            return result(True, 'similar depth + aligned + foreground frond', 12)

        # YOLO 未標出葉莖時，只允許「身分整合」，不授權切割。
        # 前景需有足夠面積、跨越多數檢查列，且深度分布連續一致。
        f_t = foreground if axis == 0 else foreground.T
        v_t = valid if axis == 0 else valid.T
        valid_rows = v_t.any(axis=1)
        covered_rows = (f_t.sum(axis=1) >= 2) & valid_rows
        row_fraction = covered_rows.sum()/max(1, valid_rows.sum())
        values = self.depth_m[foreground]
        spread = (float(np.percentile(values, 90)-np.percentile(values, 10))
                  if values.size >= self.group_min_depth_pixels else float('inf'))
        metrics += ' row_support=%.2f spread=%.0fmm' % (row_fraction, spread*1000)
        if (foreground.sum() >= self.min_overlap_pixels and foreground.sum()/nv >= 0.5
                and row_fraction >= 0.6 and spread <= self.group_max_depth_spread):
            return result(True, 'coherent foreground bridge (depth only)', 12)
        return result(False, 'no foreground frond bridge', 11)


    def _tracking_scene(self, dets):
        """Cutie 已鎖住身分後，用 YOLO 框的聯合覆蓋驗證，不重跑果串 SAM。"""
        mask = self.active_mask
        empty = np.zeros(self.depth_m.shape, dtype=bool)
        scene = dict(groups=[], leaves=[], leaf_mask=empty)
        if mask is None:
            return scene
        stats = self.depth_stats(mask)
        if stats is None:
            return scene
        boxes, scores, classes, _ = dets
        H, W = mask.shape
        area = max(1, int(mask.sum()))
        supports = []
        for i in np.where(
                (classes == self.cls_bunch) & (scores >= self.monitor_conf))[0]:
            x1, y1, x2, y2 = self.clip_xyxy(boxes[i], W, H).astype(int)
            overlap = np.zeros(mask.shape, bool)
            overlap[y1:y2, x1:x2] = mask[y1:y2, x1:x2]
            if overlap.sum()/area < 0.05:
                continue
            measured = self.depth_stats(overlap)
            if measured is None or abs(measured[0]-stats[0]) > self.group_depth_tol:
                continue
            supports.append((float(scores[i]), overlap))

        covered = np.zeros(mask.shape, bool)
        selected_scores = []
        while supports and covered.sum()/area < self.group_match_coverage:
            index = max(
                range(len(supports)),
                key=lambda j: int((supports[j][1] & ~covered).sum())*supports[j][0]
            )
            score, contribution = supports.pop(index)
            gain = int((contribution & ~covered).sum())
            if gain == 0:
                break
            covered |= contribution
            selected_scores.append(score)

        if selected_scores and covered.sum()/area >= self.group_match_coverage:
            scene['groups'] = [dict(
                mask=mask.copy(), bbox=self.mask_bbox(mask),
                depth=stats[0], score=min(selected_scores),
                parts=self.target_parts, uncertain=False,
                depth_only=bool(getattr(self, 'unclassified_occlusion', False))
            )]

        # 正常追蹤只更新 YOLO 分數與深度遮擋證據，不在每次監控呼叫 SAM。
        scene.update(self.coarse_leaf_scene(dets, mask, self.active_bbox))
        return scene


    def _base_build_scene(self, dets, threshold):
        """同一幀建立片段及葉莖遮罩，限制候選數以控制 SAM 推論負擔。"""
        boxes, scores, classes, _ = dets
        valid = self.valid_depth()
        leaf_union = np.zeros(self.depth_m.shape, bool)
        leaves = []
        reference_bbox = getattr(self, 'active_bbox', None)
        if reference_bbox is None:
            reference_bbox = getattr(self, 'candidate_bbox', None)
        leaf_indices = self.leaf_candidate_indices(dets, reference_bbox)
        for i in leaf_indices:
            mode = 2 if self.stem_pipeline_mode == 4 else self.stem_pipeline_mode
            m = self.segment(boxes[i], mode, self.cls_stem)
            if m is not None:
                leaves.append(dict(mask=m, bbox=boxes[i].copy(), score=float(scores[i])))
                leaf_union |= m
        atoms = []
        indices = sorted(np.where((classes == self.cls_bunch) & (scores >= threshold))[0],
                         key=lambda i: float(scores[i]), reverse=True)[:self.group_max_candidates]
        for i in indices:
            m = self.segment(boxes[i], self.bunch_pipeline_mode, self.cls_bunch)
            if m is None:
                continue
            # 優先用不屬於已分割葉莖的可見果面估計深度，再剔除更近的葉莖。
            stats = self.depth_stats(m & ~leaf_union)
            if stats is None:
                stats = self.depth_stats(m)
            if stats is None:
                continue
            m = m & ~(leaf_union & valid & (self.depth_m < stats[0]-self.foreground_gap))
            n, labels, comp, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 8)
            for label in range(1, n):
                if comp[label, cv2.CC_STAT_AREA] < self.group_min_component:
                    continue
                part = labels == label
                if self.depth_stats(part) is not None:
                    atoms.append(dict(mask=part, score=float(scores[i])))
        # 去除 whole-box/part-box 等重複遮罩。這不是把相鄰物體無條件 union。
        dedup = []
        for atom in sorted(atoms, key=lambda x: (int(x['mask'].sum()), x['score']), reverse=True):
            if any((atom['mask'] & d['mask']).sum()/max(1, atom['mask'].sum()) >= 0.85 for d in dedup):
                continue
            dedup.append(atom)
        self.group_debug_lines = []
        groups = self.group_atoms(dedup, leaf_union)
        rospy.loginfo_throttle(2.0, '[GROUP V2.5] atoms=%d groups=%s; checks=%s' % (
            len(dedup), [g['parts'] for g in groups], ' | '.join(dict.fromkeys(self.group_debug_lines))))
        return dict(groups=groups, leaves=leaves, leaf_mask=leaf_union)


    def _base_group_atoms(self, atoms, leaf_mask):
        # complete-link：每個新片段需與組內每一塊都通過，避免 A-B-C 串接誤併。
        groups = []
        self.group_notes = []
        for atom in atoms:
            atom['uncertain'] = False
        for i, atom in enumerate(atoms):
            for other in atoms[i+1:]:
                ok, reason = self.pair_evidence(atom['mask'], other['mask'], leaf_mask)
                if not ok and reason in ('bridge depth unknown', 'no foreground frond bridge',
                                         'edge depth insufficient', 'edge depth mixed'):
                    atom['uncertain'] = other['uncertain'] = True
        for atom in sorted(atoms, key=lambda x: x['score'], reverse=True):
            eligible = []
            for j, group in enumerate(groups):
                if len(group['members']) >= self.group_max_parts:
                    continue
                checks = [self.pair_evidence(atom['mask'], m['mask'], leaf_mask)
                          for m in group['members']]
                self.group_notes.extend(reason for _, reason in checks)
                if all(ok for ok, _ in checks):
                    eligible.append(j)
            if len(eligible) == 1:
                groups[eligible[0]]['members'].append(atom)
            else:
                # 同時可併入多顆時保留獨立片段，不能憑迭代順序猜。
                groups.append(dict(members=[atom]))
        for g in groups:
            g['mask'] = np.logical_or.reduce([m['mask'] for m in g['members']])
            g['bbox'] = self.mask_bbox(g['mask'])
            g['score'] = min(m['score'] for m in g['members'])
            g['depth'] = self.depth_stats(g['mask'])[0]
            g['parts'] = len(g['members'])
            g['uncertain'] = any(m.get('uncertain', False) for m in g['members'])
        return groups


    def _base_monitor(self, dets=None, scene=None):
        if dets is None:
            dets = self.yolo_det_all(self.detector, self.color, self.det_imgsz, self.monitor_conf)
        self.last_detections = dets
        if self.mode == 'fruit':
            scene = scene if scene is not None else self.build_scene(dets, self.monitor_conf)
            if not self.locked:
                self.consider_expansion(scene['groups'])
            group = self.match_group(scene['groups'])
            self.det_score = None if group is None else group['score']
            if group is not None:
                self.target_parts = group['parts']
                self.identity_uncertain = group['uncertain']
        else:
            idx = self.match_detection(dets, self.active_bbox, self.cls_stem)
            self.det_score = None if idx is None else float(dets[1][idx])
        self.score_wall = time.monotonic()
        if self.det_score is None:
            self.policy_checked = False
            self.policy_pending = True
            self.status = (
                'LOCK WAIT: frond YOLO identity missing; restart PBVS search'
                if self.locked and self.mode == 'frond'
                else 'WAIT: target/group identity unconfirmed'
            )
        if self.locked or self.mode != 'fruit':
            return
        stats = self.depth_stats(self.active_mask)
        if stats is None:
            self.policy_checked = False
            self.policy_pending = True
            return
        if stats[0] > self.near_distance:
            self.boundary_pending = False
            self.policy_checked_near = False
            self.policy_checked = True
            self.policy_pending = False
            self.clear_policy_count = self.leaf_count = self.low_count = 0
            self.leaf_bbox = None
            return
        self.policy_checked_near = True
        self.policy_checked = True
        self.low_count = self.low_count+1 if self.det_score is not None and self.det_score < self.low_score else 0
        # 高 YOLO 分數也檢查遮擋；分數只作輔助，不能擋住幾何檢查。
        leaf = self.find_occluding_frond(dets, scene)
        if leaf is None:
            self.leaf_count = 0
            self.leaf_bbox = None
            if self.boundary_pending:
                self.clear_policy_count = 0
                self.policy_pending = True
                self.status = 'WAIT BOUNDARY: ' + self.occlusion_reason
                return
            self.clear_policy_count += 1
            self.policy_pending = (self.det_score is None or self.det_score < self.low_score or
                                   self.clear_policy_count < self.policy_clear_checks)
            if self.det_score is None:
                self.status = 'WAIT: fruit identity unconfirmed; ' + self.occlusion_reason
            elif self.det_score < self.low_score or self.target_parts > 1:
                self.status = 'WAIT: ' + self.occlusion_reason
            else:
                self.status = 'CHECK CLEAR %d/%d' % (self.clear_policy_count, self.policy_clear_checks)
            return
        self.confirm_occluding_frond(leaf)


    def _base_output_ready(self):
        if self.mode == 'fruit' and getattr(self, 'boundary_pending', False):
            return False
        if self.manual_hold or self.expansion_pending or self.identity_uncertain or self.pose is None or self.good_count < self.confirm_frames:
            return False
        if self.locked and not self.lock_reference_valid:
            return False
        if self.det_score is None or self.score_wall is None or time.monotonic()-self.score_wall > self.score_timeout:
            return False
        if not self.locked and self.mode == 'fruit' and self.pose[2, 3] <= self.near_distance:
            if not self.policy_checked or not self.policy_checked_near or self.policy_pending:
                return False
        return True



if __name__ == '__main__':
    rospy.init_node('pipeline_tracker', anonymous=False)
    RGBDCutiePipelineTracker().spin()
