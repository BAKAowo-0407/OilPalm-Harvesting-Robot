# -*- coding: utf-8 -*-
from sys import flags
import rospy
import numpy as np
import math
from geometry_msgs.msg import Twist
from enum import Enum
import statistics
import time
from circular_saw_controller.msg import CircularSawCmd, CircularSawState

class Action():
    def __init__(self, Subscriber):
        # cmd_vel
        self.cmd_vel = cmd_vel(Subscriber)
        self.Subscriber = Subscriber
        self.NearbySequence = Enum( 'NearbySequence', \
                    'initial_dist \
                    turn_right \
                    go_straight \
                    initial_marker \
                    turn_left')
        self.current_nearby_sequence = self.NearbySequence.initial_dist.value
        self.previous_nearby_sequence = None  # 用來記錄上一次的階段
        # Odometry_param
        self.initial_robot_pose_x = 0.0
        self.initial_robot_pose_y = 0.0
        # AprilTag_param
        self.initial_marker_pose_x = 0.0
        self.initial_marker_pose_y = 0.0
        self.initial_marker_pose_theta = 0.0
        # 用來避免重複下指令
        self._last_cmd_x = None
        self._last_cmd_z = None
        self._last_cmd_angle = None

        # X 視覺對位若已超過停止距離且禁止後退，
        # 在此鎖定超過量，供後續盲伸距離補償使用。
        self.x_overshoot_mm = 0.0
        self._last_cmd_time_x = 0.0
        self._last_cmd_time_z = 0.0
        # 遲滯參數啟動時讀取一次，避免高頻控制迴圈反覆向 ROS parameter server 查詢。
        self._hyst_x_margin_mm = max(0.0, float(rospy.get_param('~hysteresis/x_exit_margin_mm', 3.0)))
        self._hyst_z_margin_mm = max(0.0, float(rospy.get_param('~hysteresis/z_exit_margin_mm', 2.0)))
        self._hyst_exit_samples = max(1, int(rospy.get_param('~hysteresis/exit_confirm_samples', 3)))
        self._hyst_sample_sec = max(0.02, float(rospy.get_param('~hysteresis/sample_interval_sec', 0.10)))

        # 車體 parking 進入容許帶後的連續穩定計時起點。
        self._parking_in_tolerance_since = None

        # other
        self.check_wait_time = 0
        self.wait_time = 0
        self.is_triggered = False

        # Nearby 專用狀態：pose 來源由 ROS 參數 nearby_pose_source 固定指定。
        # 可選 map 或 odom；Nearby 執行期間與不同輪次都不自動 fallback。
        # 既有 fnseqDeadReckoning* 不修改，其他流程仍維持原本 odom 控制。
        self._nearby_angle_inited = False
        self._nearby_dist_inited = False
        self._nearby_fp_reset_sent = False
        self._nearby_pose_source = None

    def _saturate(self, v, lo, hi):
        return max(lo, min(hi, v))

    def _soft_stop_arm(self):
        self.cmd_vel.fnPauseArm()

    def _axis_limits(self, axis_name):
        if axis_name == "X":
            lo = float(self.Subscriber.circular_saw_min_length)
            hi = float(self.Subscriber.circular_saw_max_length)
        else:
            lo = float(self.Subscriber.circular_saw_min_height)
            hi = float(self.Subscriber.circular_saw_max_height)
        return lo, hi

    def _get_axis_invert(self, axis_name):
        attr = "x_cmd_invert" if axis_name == "X" else "z_cmd_invert"
        return bool(getattr(self.Subscriber, attr, False))

    def _set_axis_invert(self, axis_name, value):
        attr = "x_cmd_invert" if axis_name == "X" else "z_cmd_invert"
        setattr(self.Subscriber, attr, bool(value))
        rospy.logwarn(f"[{axis_name} AUTO] command direction invert -> {bool(value)}")

    def _to_controller_axis_target(self, axis_name, logical_target):
        """
        將 Action 內部 logical target 轉成底層 circular_saw_controller command target。
        若 *_cmd_invert=True，使用 min+max-target 做反向映射。
        """
        lo, hi = self._axis_limits(axis_name)
        logical_target = self._saturate(float(logical_target), lo, hi)

        if self._get_axis_invert(axis_name):
            return self._saturate((lo + hi) - logical_target, lo, hi)

        return logical_target

    def _get_axis_step_params(self, axis_name):
        """
        小步部署參數，避免每一幀直接下完整視覺誤差造成震盪。
        """
        if axis_name == "X":
            step_min = float(getattr(self.Subscriber, "x_step_min_mm", 3.0))
            step_max = float(getattr(self.Subscriber, "x_step_max_mm", 15.0))
            step_gain = float(getattr(self.Subscriber, "x_step_gain", 0.30))
        else:
            step_min = float(getattr(self.Subscriber, "z_step_min_mm", 2.0))
            step_max = float(getattr(self.Subscriber, "z_step_max_mm", 10.0))
            step_gain = float(getattr(self.Subscriber, "z_step_gain", 0.30))

        # 部署預設不要太大，上限再保護一次。
        global_max = float(getattr(self.Subscriber, "visual_servo_step_max_mm", 12.0))
        step_max = min(step_max, global_max)

        return step_min, step_max, step_gain

    def _make_limited_axis_target(self, axis_name, cur_mm, err_mm, sign_positive_err_to_positive_target):
        """
        依誤差產生小步目標。
        sign_positive_err_to_positive_target:
            True  : err>0 時 target = cur + step
            False : err>0 時 target = cur - step
        """
        step_min, step_max, step_gain = self._get_axis_step_params(axis_name)

        step = abs(float(err_mm)) * step_gain
        step = max(step_min, min(step_max, step))

        direction = 1.0 if float(err_mm) > 0.0 else -1.0
        if not sign_positive_err_to_positive_target:
            direction = -direction

        target = float(cur_mm) + direction * step
        lo, hi = self._axis_limits(axis_name)
        target = self._saturate(target, lo, hi)

        return target, step



    def _get_visual_sign_invert(self, axis_name):
        attr = "x_visual_sign_invert" if axis_name == "X" else "z_visual_sign_invert"
        return bool(getattr(self.Subscriber, attr, False))

    def _set_visual_sign_invert(self, axis_name, value):
        attr = "x_visual_sign_invert" if axis_name == "X" else "z_visual_sign_invert"
        setattr(self.Subscriber, attr, bool(value))
        rospy.logwarn(f"[{axis_name} AUTO] visual error sign invert -> {bool(value)}")

    def fnRotateToRelativeLine(self, distance, Kp, v):
        if not getattr(self, "_rot_rel_inited", False):
            self._rot_rel_inited = True
            self._rot_rel_start = time.time()
            self._rot_rel_time_needed = abs(distance / (Kp * v))
            rospy.loginfo(f'time_needed:{self._rot_rel_time_needed}')

        if (time.time() - self._rot_rel_start) < self._rot_rel_time_needed:
            self.cmd_vel.fnGoStraight(Kp, v)
            return False
        else:
            self._soft_stop_arm()
            self._rot_rel_inited = False
            return True

    def fnseqDeadReckoningAngle_Time(self, target_angle, Kp, theta):
        if not getattr(self, "_dead_ang_time_inited", False):
            self._dead_ang_time_inited = True
            self._dead_ang_time_start = time.time()
            target_angle_rad = math.radians(target_angle)
            self._dead_ang_time_needed = target_angle_rad / (Kp * theta)
            rospy.loginfo(f'time_needed:{self._dead_ang_time_needed}')

        if (time.time() - self._dead_ang_time_start) < self._dead_ang_time_needed:
            self.cmd_vel.fnTurn(Kp, theta)
            return False
        else:
            self._soft_stop_arm()
            self._dead_ang_time_inited = False
            return True
    def fnseqDeadReckoningAngle(self, target_angle):
        Kp = 0.3
        threshold = 0.015  # 停止的閾值（弧度）
        target_angle_rad = math.radians(target_angle)   # 將目標角度轉換為弧度
        if not self.is_triggered:   # 初始化：如果是第一次調用，記錄初始累積角度
            self.is_triggered = True
            self.initial_total_theta = self.Subscriber.robot_2d_theta  # 使用累積的總角度作為初始角度
        current_angle = self.Subscriber.robot_2d_theta - self.initial_total_theta  # 計算當前已旋轉的角度
        remaining_angle = target_angle_rad - current_angle  # 計算剩餘的旋轉角度
        if abs(remaining_angle) < threshold:   # 判斷是否達到目標角度
            self._soft_stop_arm()  # 停止機器人
            self.is_triggered = False  # 重置觸發狀態
            return True
        else:
            self.cmd_vel.fnTurn(Kp, remaining_angle)    # 執行旋轉，正負值決定方向
            return False

    def fnseqDeadReckoning(self, dead_reckoning_dist):  # 使用里程計算移動到指定距離
        Kp = 0.2
        threshold = 0.015  # 停止的閾值
        if self.is_triggered == False:  # 如果還沒啟動，記錄初始位置
            self.is_triggered = True
            self.initial_robot_pose_x = self.Subscriber.robot_2d_pose_x
            self.initial_robot_pose_y = self.Subscriber.robot_2d_pose_y
        # 計算當前移動距離
        current_dist = self.fnCalcDistPoints(self.initial_robot_pose_x, self.Subscriber.robot_2d_pose_x, self.initial_robot_pose_y, self.Subscriber.robot_2d_pose_y)
        # 計算剩餘距離
        remaining_dist = dead_reckoning_dist - math.copysign(1, dead_reckoning_dist) * current_dist
        # 判斷是否達到目標距離
        if abs(remaining_dist) < threshold:  # 進入停止條件
            self._soft_stop_arm()
            self.is_triggered = False
            return True
        else:
            # 計算速度並保持方向
            self.cmd_vel.fnGoStraight(Kp, remaining_dist)
            return False
    def fnSeqMarkerDistanceValid(self):
        Kp = 0.02
        dist = math.sqrt(self.Subscriber.marker_2d_pose_x**2 + self.Subscriber.marker_2d_pose_y**2)
        if self.TFConfidence() and dist != 0: #pin &->and
            return True
        else:
            # rospy.logwarn("Confidence Low")
            return False

    def fnSeqChangingtheta(self, threshod): #旋轉到marker的theta值為0, threshod為角度誤差值
        Kp = 0.02
        if self.TFConfidence():
            # self.marker_2d_theta= self.TrustworthyMarker2DTheta(3)
            # print("desired_angle_turn", self.marker_2d_theta)
            # print("threshod", threshod)
            if abs(self.Subscriber.marker_2d_theta) < threshod  :
                self._soft_stop_arm()
                if self.check_wait_time > 20 :
                    self.check_wait_time = 0
                    return True
                else:
                    self.check_wait_time =self.check_wait_time  + 1
                    return False
            else:
                self.cmd_vel.fnTurn(Kp, -self.Subscriber.marker_2d_theta)
                self.check_wait_time = 0
                return False
        else:
            self.check_wait_time = 0
            return False
    def _get_nearby_map_pose(self):
        """取得 map pose；尚未收到時回傳 None。"""
        if not bool(getattr(self.Subscriber, "is_map_pose_received", False)):
            return None

        required = (
            "robot_map_pose_x",
            "robot_map_pose_y",
            "robot_map_theta",
        )
        if not all(hasattr(self.Subscriber, name) for name in required):
            return None

        return (
            float(self.Subscriber.robot_map_pose_x),
            float(self.Subscriber.robot_map_pose_y),
            float(self.Subscriber.robot_map_theta),
        )

    def _get_nearby_odom_pose(self):
        """取得 odom pose；尚未收到時回傳 None。"""
        if not bool(getattr(self.Subscriber, "is_odom_received", False)):
            return None

        required = (
            "robot_2d_pose_x",
            "robot_2d_pose_y",
            "robot_2d_theta",
        )
        if not all(hasattr(self.Subscriber, name) for name in required):
            return None

        return (
            float(self.Subscriber.robot_2d_pose_x),
            float(self.Subscriber.robot_2d_pose_y),
            float(self.Subscriber.robot_2d_theta),
        )

    def _select_nearby_pose_source(self):
        """
        map：整段 Nearby 一律使用 robot_map_*。
        odom：整段 Nearby 一律使用 robot_2d_*。
        """
        configured = str(getattr(self.Subscriber, "nearby_pose_source", "map")).strip().lower()

        if configured not in ("map", "odom"):
            rospy.logerr_throttle(1.0,f"[NEARBY] invalid nearby_pose_source={configured!r}; allowed values are 'map' and 'odom'. Vehicle stopped.")
            self._nearby_pose_source = None
            return None

        # 每次 Nearby 都使用同一個設定；保留 lock 只為避免階段間狀態不一致。
        if self._nearby_pose_source != configured:
            self._nearby_pose_source = configured
            rospy.logwarn(f"[NEARBY] fixed pose source: {configured.upper()}")

        return self._nearby_pose_source

    def _get_nearby_pose(self):
        """依已鎖定的 Nearby pose source 取得目前位置。"""
        if self._nearby_pose_source == "map":
            return self._get_nearby_map_pose()
        if self._nearby_pose_source == "odom":
            return self._get_nearby_odom_pose()
        return None

    def _reset_nearby_motion_state(self, clear_source=False):
        """清除 Nearby dead-reckoning 階段狀態。"""
        self._nearby_angle_inited = False
        self._nearby_dist_inited = False

        if clear_source:
            self._nearby_pose_source = None

    def fnseqDeadReckoningAngleNearby(self, target_angle):
        """Nearby 專用旋轉控制，使用已鎖定的 map 或 odom pose。"""
        pose = self._get_nearby_pose()
        source = self._nearby_pose_source or "unknown"

        if pose is None:
            self.cmd_vel.fnStopVehicle()
            rospy.logwarn_throttle(
                1.0,
                f"[NEARBY {source.upper()}] pose unavailable during angle control; "
                "vehicle stopped. Pose source will not switch mid-motion."
            )
            return False

        _, _, current_theta = pose
        kp = 0.3
        threshold = 0.015
        target_angle_rad = math.radians(float(target_angle))

        if not self._nearby_angle_inited:
            self._nearby_angle_inited = True
            self._nearby_angle_start = current_theta
            rospy.loginfo(
                f"[NEARBY {source.upper()} ANGLE] start={current_theta:.4f}rad, "
                f"target_delta={target_angle_rad:.4f}rad"
            )

        rotated = current_theta - self._nearby_angle_start
        remaining = target_angle_rad - rotated

        rospy.loginfo_throttle(
            0.5,
            f"[NEARBY {source.upper()} ANGLE] current={current_theta:.4f}, "
            f"rotated={rotated:.4f}, remaining={remaining:.4f}rad"
        )

        if abs(remaining) < threshold:
            self.cmd_vel.fnStopVehicle()
            self._nearby_angle_inited = False
            return True

        self.cmd_vel.fnTurn(kp, remaining)
        return False

    def fnseqDeadReckoningNearby(self, target_distance):
        """Nearby 專用直線控制，使用已鎖定的 map 或 odom pose。"""
        pose = self._get_nearby_pose()
        source = self._nearby_pose_source or "unknown"

        if pose is None:
            self.cmd_vel.fnStopVehicle()
            rospy.logwarn_throttle(
                1.0,
                f"[NEARBY {source.upper()}] pose unavailable during distance control; "
                "vehicle stopped. Pose source will not switch mid-motion."
            )
            return False

        current_x, current_y, _ = pose
        kp = 0.2
        threshold = 0.015
        target_distance = float(target_distance)

        if not self._nearby_dist_inited:
            self._nearby_dist_inited = True
            self._nearby_start_x = current_x
            self._nearby_start_y = current_y
            rospy.loginfo(
                f"[NEARBY {source.upper()} Distance] "
                f"start=({current_x:.4f}, {current_y:.4f}), "
                f"target={target_distance:.4f}m"
            )

        travelled = self.fnCalcDistPoints(
            self._nearby_start_x,
            current_x,
            self._nearby_start_y,
            current_y,
        )
        remaining = (
            target_distance
- math.copysign(1.0, target_distance) * travelled
        )

        rospy.loginfo_throttle(
            0.5,
            f"[NEARBY {source.upper()} Distance] "
            f"current=({current_x:.4f}, {current_y:.4f}), "
            f"travelled={travelled:.4f}, remaining={remaining:.4f}m"
        )

        if abs(remaining) < threshold:
            self.cmd_vel.fnStopVehicle()
            self._nearby_dist_inited = False
            return True

        self.cmd_vel.fnGoStraight(kp, remaining)
        return False

    def fnSeqMovingNearbyParkingLot(self, desired_dist_threshold):
        """
        initial_dist 使用當下 FoundationPose 結果判斷是否需要移車。
        pose 來源由 ROS 參數 nearby_pose_source 固定指定為 map 或 odom。
        FoundationPose reset 與 detection disable 只送一次。
        Nearby 不列入 PBVS 的 vision_required_sequences。
        Nearby 完成後清除來源鎖定；其他流程仍使用原本 odom。
        """
        err = 0.05

        if self.current_nearby_sequence != self.previous_nearby_sequence:
            rospy.loginfo("current_nearby_sequence {0}".format(self.NearbySequence(self.current_nearby_sequence)))
            self.previous_nearby_sequence = self.current_nearby_sequence

        if self.current_nearby_sequence == self.NearbySequence.initial_dist.value:
            # 尚未 reset FoundationPose 前，先用目前視覺結果判斷是否需要移車。
            if not self.TFConfidence():
                self.cmd_vel.fnStopVehicle()
                return False

            self.initial_marker_pose_theta = self.TrustworthyMarker2DTheta(5)
            self.initial_marker_pose_x = self.Subscriber.marker_2d_pose_x
            self.initial_marker_pose_y = self.Subscriber.marker_2d_pose_y
            self.desired_dist_diff = (abs(self.initial_marker_pose_x) - float(desired_dist_threshold))

            rospy.loginfo(f"[NEARBY] desired_dist_diff={self.desired_dist_diff:.4f}m")

            # 已經足夠接近，不需要移車，也不重置 FoundationPose。
            if abs(self.initial_marker_pose_x) <= abs(float(desired_dist_threshold)):
                self.cmd_vel.fnStopVehicle()
                self._reset_nearby_motion_state(clear_source=True)
                self._nearby_fp_reset_sent = False
                return True

            # 確定需要移車後，依 nearby_pose_source 使用固定 pose source。
            source = self._select_nearby_pose_source()
            pose = self._get_nearby_pose()

            if source is None or pose is None:
                self.cmd_vel.fnStopVehicle()
                configured = str(getattr(self.Subscriber, "nearby_pose_source", "map")).strip().lower()
                rospy.logwarn_throttle(1.0,f"[NEARBY] selected {configured.upper()} pose is unavailable; vehicle stopped and waiting. No automatic fallback.")
                return False

            pose_x, pose_y, pose_theta = pose
            self.initial_robot_pose_theta = pose_theta
            self.initial_robot_pose_x = pose_x
            self.initial_robot_pose_y = pose_y

            camera_side, camera_y = self.Subscriber.get_camera_side_from_tf()

            if camera_side == "right":
                self.first_turn_deg = 90
            elif camera_side == "left":
                self.first_turn_deg = -90
            else:
                rospy.logwarn(f"[PBVS] camera_y={camera_y:.3f}m near center; use right-side turn strategy.")
                self.first_turn_deg = 90

            self.second_turn_deg = -self.first_turn_deg

            # 確定要進行 Nearby 後，只執行一次 reset / detection disable。
            if not self._nearby_fp_reset_sent:
                # Publish actual non-vision phase before disabling vision/resetting target.
                self.Subscriber.publish_display_phase('dead_reckoning')
                self.Subscriber.fnDetectionAllowed(pose_detection=False,det_select_mode="nearest_depth",)
                self.Subscriber.fnHarvestDone()
                self._nearby_fp_reset_sent = True
                rospy.logwarn("[NEARBY] FoundationPose reset sent once; detection disabled.")

            self._reset_nearby_motion_state(clear_source=False)
            self.current_nearby_sequence = self.NearbySequence.turn_right.value

            rospy.loginfo(
                f"[PBVS] Nearby uses locked {source.upper()} pose: "
                f"start=({pose_x:.4f}, {pose_y:.4f}, {pose_theta:.4f}), "
                f"camera_side={camera_side}, camera_y={camera_y:.3f}m, "
                f"first_turn={self.first_turn_deg}, "
                f"second_turn={self.second_turn_deg}"
            )
            return False

        if self.current_nearby_sequence == self.NearbySequence.turn_right.value:
            if self.fnseqDeadReckoningAngleNearby(self.first_turn_deg):
                self.current_nearby_sequence = self.NearbySequence.go_straight.value
            return False

        if self.current_nearby_sequence == self.NearbySequence.go_straight.value:
            fwd = -(self.desired_dist_diff + err + float(self.Subscriber.spin_forward_comp))
            if self.fnseqDeadReckoningNearby(fwd):
                self.current_nearby_sequence = self.NearbySequence.turn_left.value
            return False

        if self.current_nearby_sequence == self.NearbySequence.turn_left.value:
            if self.fnseqDeadReckoningAngleNearby(self.second_turn_deg):
                self.cmd_vel.fnStopVehicle()

                source = self._nearby_pose_source or "unknown"

                self.current_nearby_sequence = self.NearbySequence.initial_dist.value
                self.previous_nearby_sequence = None
                self._reset_nearby_motion_state(clear_source=True)
                self._nearby_fp_reset_sent = False
                self.check_wait_time = 0

                rospy.loginfo(f"[NEARBY {source.upper()}] completed. Subsequent PBVS stages return to their original odom/vision control.")
                return True
            return False

        # 非預期狀態：安全停止並重置 Nearby 狀態機。
        self.cmd_vel.fnStopVehicle()
        self.current_nearby_sequence = self.NearbySequence.initial_dist.value
        self.previous_nearby_sequence = None
        self._reset_nearby_motion_state(clear_source=True)
        self._nearby_fp_reset_sent = False
        return False

    def fnSeqParking(self, tolerance, kp):
        """
        車體 parking 水平對位。

        完成條件：
1. marker_2d_pose_y 一進入 tolerance，立即發布零速停止車體。
2. 在停止狀態下，連續維持 parking_stable_time_sec 秒都在容許帶內。
3. 中途只要離開容許帶，穩定計時立即歸零並重新修正。
4. TF / Confidence 中斷時立即停止車體，不能沿用上一筆速度。
        """
        # Parking targets the inner half of the original hard lateral limit.
        tolerance = 0.5 * max(0.0, abs(float(tolerance)))
        stable_time_sec = max(
            0.0,
            float(getattr(self.Subscriber, "parking_stable_time_sec", 2.0))
        )

        # 視覺失效時必須立刻停止底盤，並取消穩定計時。
        if not self.TFConfidence():
            self.cmd_vel.fnStopVehicle()
            self._parking_in_tolerance_since = None
            rospy.logwarn_throttle(
                1.0,
                "[PARKING] TF/Confidence 不足，車體立即停止並等待有效姿態。"
            )
            return False

        err_y_m = float(self.Subscriber.marker_2d_pose_y)
        now = time.monotonic()

        rospy.loginfo_throttle(
            0.5,
            f"[PARKING] err_y={err_y_m:.4f}m, "
            f"tol={tolerance:.4f}m, kp={kp:.3f}"
        )

        # 進入容許帶：立刻停止底盤並開始連續穩定計時。
        if abs(err_y_m) <= tolerance:
            self.cmd_vel.fnStopVehicle()

            if self._parking_in_tolerance_since is None:
                self._parking_in_tolerance_since = now
                rospy.loginfo(
                    f"[PARKING HOLD] 進入容許帶，車體立即停止。"
                    f"err={err_y_m:.4f}m，需穩定 {stable_time_sec:.2f}s"
                )

            held_sec = now - self._parking_in_tolerance_since

            rospy.loginfo_throttle(
                0.25,
                f"[PARKING HOLD] err={err_y_m:.4f}m, "
                f"held={held_sec:.2f}/{stable_time_sec:.2f}s"
            )

            if held_sec >= stable_time_sec:
                rospy.loginfo(
                    f"[PARKING] SUCCESS：連續 {held_sec:.2f}s 位於容許帶內，"
                    f"err={err_y_m:.4f}m, tol={tolerance:.4f}m"
                )
                self.cmd_vel.fnStopVehicle()
                self._parking_in_tolerance_since = None
                return True

            return False

        # 離開容許帶：清除計時，重新發布修正速度。
        if self._parking_in_tolerance_since is not None:
            rospy.logwarn(
                f"[PARKING HOLD] 離開容許帶，穩定計時歸零。"
                f"err={err_y_m:.4f}m, tol={tolerance:.4f}m"
            )
        self._parking_in_tolerance_since = None

        self.cmd_vel.fnGoStraight(kp, err_y_m)
        return False
    def fnSeqdecide(self, decide_dist, horizontal_dist):#decide_dist偏離多少公分要後退
        if self.TFConfidence():
            dist_ok = (abs(self.Subscriber.marker_2d_pose_x) <= abs(decide_dist) + 0.05)
            # Do not add 50 mm to the lateral limit; retain reserve for raw observations.
            horiz_ok = (abs(self.Subscriber.marker_2d_pose_y) <= 0.75 * abs(horizontal_dist))
            # rospy.loginfo(f'Distance: {abs(self.marker_2d_pose_x)-abs(decide_dist)}, horiz: {abs(self.marker_2d_pose_y)-abs(horizontal_dist)}')
            # rospy.loginfo(f'dist_ok: {dist_ok}, horiz_ok: {horiz_ok}')
            return (dist_ok and horiz_ok, dist_ok)

    def fnseqMoveToMarkerDist(self, marker_dist): #(使用marker)前後移動到距離marker_dist公尺的位置
        Kp = 0.2
        if(abs(marker_dist) < 2.0):
            threshold = 0.015
        else:
            threshold = 0.03

        dist = math.sqrt(self.Subscriber.marker_2d_pose_x**2 + self.Subscriber.marker_2d_pose_y**2)
        if dist < (abs(marker_dist)-threshold):
            self.cmd_vel.fnGoStraight(Kp, marker_dist - dist)
            return False
        elif dist > (abs(marker_dist)+threshold):
            self.cmd_vel.fnGoStraight(Kp, marker_dist - dist)
            return False
        else:
            self._soft_stop_arm()
            return True
    def fnCalcDistPoints(self, x1, x2, y1, y2):
        return math.sqrt((x1 - x2) ** 2. + (y1 - y2) ** 2.)

    def TrustworthyMarker2DTheta(self, wait_time):
        """在 wait_time 內回傳 None，時間到才計算中位數"""
        if not getattr(self, "_trust_theta_inited", False):
            self._trust_theta_inited = True
            self._trust_theta_start = time.time()
            self._trust_theta_list = []

        if (time.time() - self._trust_theta_start) < wait_time:
            self._trust_theta_list.append(self.Subscriber.marker_2d_theta)
            return None  # 回傳 None 告訴外層「我還在收集」

        # 時間到，重置狀態以供下次使用
        self._trust_theta_inited = False
        data = self._trust_theta_list

        if len(data) == 0:
            return self.Subscriber.marker_2d_theta
        if len(data) == 1:
            return data[0]

        threshold = 0.5
        mean = statistics.mean(data)
        stdev = statistics.stdev(data)
        upcutoff = mean + threshold * stdev
        downcutoff = mean - threshold * stdev
        clean_list = [i for i in data if downcutoff <= i <= upcutoff]
        if not clean_list:
            rospy.logwarn_throttle(1.0, "[PBVS] Clean list is empty, falling back to raw median.")
            return statistics.median(data)

        return statistics.median(clean_list)
    def _mm_step(self, err_m, mm_min, mm_max, k=1.0):
        """
        依誤差自動調整步長（m→mm）：
- err_m: 距離誤差 (m)，取絕對值
- 先用線性 k*|err_mm|，最後夾在 [mm_min, mm_max]
        """
        err_mm = abs(float(err_m)) * 1000.0
        raw = k * err_mm
        return int(max(mm_min, min(mm_max, raw)))

    def _dead_move_axis(self, axis_name, target, tolerance_mm,
                        get_cur_fn, send_axis_cmd_fn, speed):
        """
        共用 1D 目標控制。

        內部 target 一律使用 logical coordinate，也就是與 circular_saw_state.x_pos / z_pos
        同方向的座標。實際送給 controller 前，會依 x_cmd_invert / z_cmd_invert
        自動轉成 controller command target。

        不做自動反向修正；若方向相反，請在 launch 手動設定 x_cmd_invert / z_cmd_invert。
        """
        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logwarn(f"{axis_name}: 尚未接收到手臂狀態，等待中...")
            return False

        lo, hi = self._axis_limits(axis_name)
        target = self._saturate(float(target), lo, hi)
        cur = float(get_cur_fn(st))

        # 不做自動反向修正：X/Z 命令方向只由 launch 內的 x_cmd_invert / z_cmd_invert 決定。
        d = target - cur

        # --- 1) 現在位置已經在目標附近 → 視為完成，送一次 Stop ---
        if abs(d) <= tolerance_mm:
            self._soft_stop_arm()
            if axis_name == "X":
                self._last_cmd_x = None
            else:
                self._last_cmd_z = None
            return True

        # --- 2) 還沒到，但檢查「上一個 logical 目標」是否已經到位 ---
        if axis_name == "X":
            last_cmd = self._last_cmd_x
        else:
            last_cmd = self._last_cmd_z

        MIN_CMD_DELTA = 1.0

        if last_cmd is not None:
            remaining_to_last = float(last_cmd) - cur
            now = time.monotonic()
            if axis_name == "X":
                last_cmd_time = self._last_cmd_time_x
            else:
                last_cmd_time = self._last_cmd_time_z
            resend_sec = float(getattr(self.Subscriber, "axis_cmd_resend_sec", 0.3))
            # 上一筆位置還沒到
            if abs(remaining_to_last) > tolerance_mm:
                # 尚未到重送時間，繼續等
                if now - last_cmd_time < resend_sec:
                    return False

                # 重新發布「上一個目標」，不能改送本輪新算的目標
                controller_target = self._to_controller_axis_target(axis_name,last_cmd)

                rospy.logwarn_throttle(
                    0.5,
                    f"[{axis_name} CMD RESEND] "
                    f"cur={cur:.1f}mm, "
                    f"last_target={last_cmd:.1f}mm, "
                    f"remaining={remaining_to_last:.1f}mm"
                )

                send_axis_cmd_fn(int(round(controller_target)),speed)

                if axis_name == "X":
                    self._last_cmd_time_x = now
                else:
                    self._last_cmd_time_z = now

                return False

            if abs(target - float(last_cmd)) < MIN_CMD_DELTA:
                return False

        # --- 3) 第一筆命令，或上一筆完成後的新目標 ---
        controller_target = self._to_controller_axis_target(axis_name, target)

        rospy.loginfo(
            f"[{axis_name} CMD MAP] logical={target:.1f}mm -> "
            f"controller={controller_target:.1f}mm, "
            f"cur={cur:.1f}mm, invert={self._get_axis_invert(axis_name)}"
        )

        send_axis_cmd_fn(int(round(controller_target)), speed)
        now = time.monotonic()

        if axis_name == "X":
            self._last_cmd_x = target
            self._last_cmd_time_x = now
        else:
            self._last_cmd_z = target
            self._last_cmd_time_z = now

        return False

    def _dead_move_rel_axis(self, delta, get_cur_fn):
        st = self.Subscriber.circular_saw_state
        if st is None:
            return None
        cur = float(get_cur_fn(st))
        return cur + float(delta)



    def DeadMoveZ(self, target_z, z_tolerance=2, speed=2000):
        Z_MIN = float(self.Subscriber.circular_saw_min_height)
        Z_MAX = float(self.Subscriber.circular_saw_max_height)
        target_z = self._saturate(float(target_z), Z_MIN, Z_MAX)

        return self._dead_move_axis(
            "Z",
            target_z,
            z_tolerance,
            lambda st: st.z_pos,
            lambda z, spd: self.cmd_vel.fnSawUpDown(z, speed=spd),
            speed
        )

    def DeadMoveZRel(self, delta_z):
        st = self.Subscriber.circular_saw_state
        if st is None:
            return None
        return st.z_pos + float(delta_z)



    def DeadMoveX(self, target_x, x_tolerance=2, speed=2000):
        L_MIN = float(self.Subscriber.circular_saw_min_length)
        L_MAX = float(self.Subscriber.circular_saw_max_length)
        target_x = self._saturate(float(target_x), L_MIN, L_MAX)

        return self._dead_move_axis(
            "X",
            target_x,
            x_tolerance,
            lambda st: st.x_pos,
            lambda x, spd: self.cmd_vel.fnSawForwardBackward(x, speed=spd),
            speed
        )

    def DeadMoveXRel(self, delta_x):
        st = self.Subscriber.circular_saw_state
        if st is None:
            return None
        return st.x_pos + float(delta_x)

    def reset_pre_cut_verification(self):
        """切割前檢查重新開始；不可沿用前一輪的靜止證據。"""
        self._precut_ok_since = None
        self._precut_hold_issued = False
        self._precut_anchor_xz = None
        self._precut_last_feedback_xz = None
        self._precut_last_checked_at = None
        self._precut_passed_at = None
        self._precut_bad_axis = None
        self._precut_bad_count = 0
        self._precut_bad_sample_at = None
        self._precut_last_stamp = None
        self._precut_y_reference = None

    def _precut_errors(self):
        s = self.Subscriber
        if s.circular_saw_state is None:
            return None
        st = s.circular_saw_state
        x_err = (float(s.marker_2d_pose_x) - float(s.x_circular_saw_target)) * 1000.0
        z_err = float(s.marker_2d_pose_z) * 1000.0
        return x_err, z_err, st

    def pre_cut_gate_is_valid(self):
        """開鋸前最後檢查：只接受剛通過二次驗證且位置未改變的狀態。"""
        t = self._precut_errors()
        if t is None or self._precut_passed_at is None or not self.Subscriber.arm_feedback_fresh():
            return False
        x_err, z_err, st = t
        now = time.monotonic()
        if now - self._precut_passed_at > 1.0:
            return False
        if (not math.isfinite(x_err) or not math.isfinite(z_err)
                or abs(float(st.saw_speed)) > 5.0):
            return False
        if not (self.TFConfidence()
                and self.Subscriber.sub_detectionConfidence.state == 'STABLE'
                and self.Subscriber.sub_detectionConfidence.pose_detection
                and self.Subscriber.sub_detectionConfidence.pose_confidence >= self.Subscriber.confidence_minimum):
            return False
        if self._precut_last_feedback_xz is None:
            return False
        x, z = float(st.x_pos), float(st.z_pos)
        limit = max(1.0, float(self.Subscriber.axis_motion_tolerance_mm))
        if (not math.isfinite(x) or not math.isfinite(z)
                or abs(x - self._precut_last_feedback_xz[0]) > limit
                or abs(z - self._precut_last_feedback_xz[1]) > limit):
            return False
        return (self._precut_y_reference is not None
                and self._precut_y_in_band()
                and abs(x_err) <= float(self.Subscriber.x_tolerance_mm)
                and abs(z_err) <= float(self.Subscriber.z_tolerance_mm))

    def _precut_y_in_band(self):
        s = self.Subscriber
        y = float(s.marker_2d_pose_y)
        limit = float(s.camera_horizon_alignment_threshold)
        return math.isfinite(y) and math.isfinite(limit) and limit > 0 and abs(y) <= 0.75 * limit

    def fnVerifyPreCutXZ(self):
        """切割前停機穩定驗證；回傳 WAIT / X / Z / OK / ABORT。"""
        if not hasattr(self, '_precut_ok_since'):
            self.reset_pre_cut_verification()
        data = self._precut_errors()
        if data is None or not self.Subscriber.arm_feedback_fresh():
            self.reset_pre_cut_verification()
            self.cmd_vel.fnCircularStop()
            return 'WAIT'
        x_err, z_err, st = data
        x, z = float(st.x_pos), float(st.z_pos)
        if not all(math.isfinite(v) for v in (x_err, z_err, x, z)):
            self.cmd_vel.fnCircularStop()
            return 'ABORT'
        if abs(float(st.saw_speed)) > 5.0:
            self.cmd_vel.fnCircularStop()
            return 'ABORT'
        if not self.TFConfidence():
            self.reset_pre_cut_verification()
            self.cmd_vel.fnCircularStop()
            return 'WAIT'

        x_tol = float(self.Subscriber.x_tolerance_mm)
        z_tol = float(self.Subscriber.z_tolerance_mm)
        rospy.loginfo_throttle(0.5,
            f'[VERIFY XZ] X_err={x_err:+.1f}/{x_tol:.1f}mm, '
            f'Z_err={z_err:+.1f}/{z_tol:.1f}mm')

        if x_err < -x_tol and not bool(self.Subscriber.circular_saw_allow_retract):
            self.cmd_vel.fnCircularStop()
            return 'ABORT'
        # 單一超標立即停止並取消合格計時；僅持續超標才消耗返修次數。
        # 不放寬最終 X/Z 容許值，也不把重複 TF 當成新觀測。
        now = time.monotonic()
        stamp = getattr(self.Subscriber, '_precut_tf_stamp', None)
        if stamp is None or not math.isfinite(stamp):
            self.reset_pre_cut_verification()
            self.cmd_vel.fnCircularStop()
            return 'WAIT'
        if self._precut_last_stamp is not None and stamp < self._precut_last_stamp:
            self.reset_pre_cut_verification()
            self.cmd_vel.fnCircularStop()
            return 'WAIT'
        fresh = self._precut_last_stamp is None or stamp > self._precut_last_stamp
        if self._precut_last_stamp is not None and stamp - self._precut_last_stamp > 0.6:
            self.reset_pre_cut_verification()
            self.cmd_vel.fnCircularStop()
        self._precut_last_stamp = stamp
        bad = 'Z' if abs(z_err) > z_tol else ('X' if abs(x_err) > x_tol else None)
        if bad is not None:
            self._precut_ok_since = None
            self._precut_passed_at = None
            self._precut_hold_issued = False
            self.cmd_vel.fnCircularStop()
            if bad != self._precut_bad_axis:
                self._precut_bad_axis = bad
                self._precut_bad_count = 0
                self._precut_bad_sample_at = None
            if fresh and (self._precut_bad_sample_at is None or
                    now - self._precut_bad_sample_at >= self._hyst_sample_sec):
                self._precut_bad_count += 1
                self._precut_bad_sample_at = now
            rospy.logwarn_throttle(0.5, f'[VERIFY XZ] {bad} outside strict tolerance; '
                f'confirmed={self._precut_bad_count}/{max(3, self._hyst_exit_samples)}')
            if self._precut_bad_count >= max(3, self._hyst_exit_samples):
                self.reset_pre_cut_verification()
                return bad
            return 'WAIT'
        self._precut_bad_axis = None
        self._precut_bad_count = 0
        self._precut_bad_sample_at = None

        if not self._precut_y_in_band():
            self.reset_pre_cut_verification()
            self.cmd_vel.fnCircularStop()
            rospy.logwarn_throttle(0.5, "[VERIFY XYZ] lateral outside initial band; re-park required")
            return "WAIT"

        # 視覺合格後第一次進入：先強制停機，將內部目標同步到實際回授。
        # 避免將「停止前最後的小步目標」錯當成仍須追到的位置。
        if not self._precut_hold_issued:
            self.cmd_vel.fnCircularStop()
            self._precut_hold_issued = True
            self._precut_anchor_xz = (x, z)
            self._precut_last_feedback_xz = (x, z)
            self._precut_ok_since = None
            rospy.loginfo('[VERIFY XZ] hold issued; start checking feedback stability')
            return 'WAIT'

        # 不再檢查 |feedback - old_command|，而是監督停止後的物理位置變化。
        # 即使視覺誤差在容許範圍內，軸仍在移動就不能累積穩定時間。
        now = time.monotonic()
        physical_tol = max(1.0, float(self.Subscriber.axis_motion_tolerance_mm))
        anchor_x, anchor_z = self._precut_anchor_xz
        drift_x, drift_z = abs(x - anchor_x), abs(z - anchor_z)
        if drift_x > physical_tol or drift_z > physical_tol:
            self._precut_anchor_xz = (x, z)
            self._precut_ok_since = None
            self._precut_passed_at = None
            rospy.loginfo_throttle(0.5,
                f'[VERIFY XZ] physical feedback moving X={drift_x:.1f}, '
                f'Z={drift_z:.1f}mm; restart stable timer')
            self.cmd_vel.fnPauseArm()
            return 'WAIT'

        self.cmd_vel.fnPauseArm()
        self._precut_last_feedback_xz = (x, z)
        self._precut_last_checked_at = now
        if self._precut_ok_since is None:
            self._precut_ok_since = now
        held = now - self._precut_ok_since
        required = max(0.0, float(self.Subscriber.zx_stable_time_sec))
        rospy.loginfo_throttle(0.5,
            f'[VERIFY XZ] visual OK; physical drift X={drift_x:.1f}, '
            f'Z={drift_z:.1f}mm; hold {held:.2f}/{required:.2f}s')
        if held >= required and fresh:
            self._precut_y_reference = float(self.Subscriber.marker_2d_pose_y)
            self._precut_passed_at = now
            rospy.loginfo("[VERIFY XYZ] Y reference=%+.1fmm", 1000*self._precut_y_reference)
            return 'OK'
        return 'WAIT'

    def _reset_axis_hysteresis(self, axis):
        """重置指定軸停止區狀態，不影響另一軸及切割前的嚴格驗證。"""
        setattr(self, f'_{axis}_in_tolerance_since', None)
        setattr(self, f'_{axis}_hyst_exit_count', 0)
        setattr(self, f'_{axis}_hyst_last_sample_at', None)
        setattr(self, f'_{axis}_hyst_stable_paused', False)
        setattr(self, f'_{axis}_hyst_last_stamp', None)

    def _axis_hysteresis_hold(self, axis, raw_err_mm, enter_tol_mm, now):
        """內部對位目標比最終精度更嚴；外帶僅緩衝，不可宣告完成。"""
        s = self.Subscriber
        entry_attr = f'_{axis}_in_tolerance_since'
        count_attr = f'_{axis}_hyst_exit_count'
        sample_attr = f'_{axis}_hyst_last_sample_at'
        stamp_attr = f'_{axis}_hyst_last_stamp'
        paused_attr = f'_{axis}_hyst_stable_paused'
        margin = self._hyst_x_margin_mm if axis == 'x' else self._hyst_z_margin_mm
        # 以原退出裕度作內縮量，最多內縮 40%（預設 Z 3mm、X 12mm）。
        inner = enter_tol_mm - min(margin, enter_tol_mm * 0.4)
        # 禁止後退時，已偏近但仍合格的 X 不應被要求反向移動。
        if axis == 'x' and raw_err_mm < 0 and not s.circular_saw_allow_retract:
            inner = enter_tol_mm
        magnitude = abs(raw_err_mm)
        stamp = getattr(s, '_precut_tf_stamp', None)
        if stamp is None or not math.isfinite(stamp) or not math.isfinite(magnitude):
            self._soft_stop_arm()
            self._reset_axis_hysteresis(axis)
            return 'HOLD'
        previous = getattr(self, stamp_attr, None)
        fresh = previous is None or stamp > previous
        if previous is not None and stamp < previous:
            self._soft_stop_arm()
            self._reset_axis_hysteresis(axis)
            return 'HOLD'
        if previous is not None and stamp - previous > 0.6:
            self._soft_stop_arm()
            self._reset_axis_hysteresis(axis)
        setattr(self, stamp_attr, stamp)
        entered_at = getattr(self, entry_attr, None)
        if entered_at is None:
            if magnitude > inner:
                return 'OUTSIDE'
            setattr(self, entry_attr, now)
            setattr(self, count_attr, 0)
            setattr(self, sample_attr, None)
            setattr(self, paused_attr, False)
            self.cmd_vel.fnCircularStop()  # 同步實際 X/Z 回授，避免下一軸重送舊目標
            rospy.loginfo(f'[{axis.upper()} HYST] inner target ±{inner:.1f}mm; strict limit ±{enter_tol_mm:.1f}mm')
        self._soft_stop_arm()
        setattr(self, f'_last_cmd_{axis}', None)
        if magnitude <= inner:
            setattr(self, count_attr, 0)
            setattr(self, sample_attr, None)
            if getattr(self, paused_attr, False):
                setattr(self, entry_attr, now)
                setattr(self, paused_attr, False)
            held = now - getattr(self, entry_attr)
            stable_sec = max(0.0, float(s.zx_stable_time_sec))
            rospy.loginfo_throttle(0.5, f'[{axis.upper()} HYST HOLD] err={raw_err_mm:+.1f}mm; '
                f'inner=±{inner:.1f}mm hold={held:.2f}/{stable_sec:.2f}s')
            return 'DONE' if held >= stable_sec and fresh else 'HOLD'
        # 內帶外不累積完成時間；短暫波動不立即移動，持續超出才修正。
        setattr(self, paused_attr, True)
        last_sample = getattr(self, sample_attr, None)
        if fresh and (last_sample is None or now - last_sample >= self._hyst_sample_sec):
            setattr(self, count_attr, getattr(self, count_attr, 0) + 1)
            setattr(self, sample_attr, now)
        rospy.loginfo_throttle(0.5, f'[{axis.upper()} HYST BUFFER] err={raw_err_mm:+.1f}mm; '
            f'inner=±{inner:.1f}mm; confirmed={getattr(self, count_attr, 0)}/{max(3,self._hyst_exit_samples)}')
        if getattr(self, count_attr, 0) >= max(3, self._hyst_exit_samples):
            self._reset_axis_hysteresis(axis)
            return 'RESUME'
        return 'HOLD'

    def fnControlArmBasedOnFruitZ(self, speed=800):
        """
        Z 軸視覺對位。

        完成條件：
1. 進入內縮目標帶後停機，保留嚴格驗證裕度。
2. 連續維持 zx_stable_time_sec 秒在內帶才完成。
3. 內帶外停止計時，持續超標才恢復小步修正。
        """
        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logwarn_throttle(1.0, "Z: 尚未接收到手臂狀態")
            return False

        if not self.Subscriber.arm_feedback_fresh():
            self.cmd_vel.fnCircularStop()
            self._reset_axis_hysteresis('z')
            return False

        if not self.TFConfidence():
            # 視覺信心不足時，不允許沿用舊命令繼續前進。
            self._soft_stop_arm()
            self._reset_axis_hysteresis("z")
            self._last_cmd_z = None
            return False

        if not getattr(self, "_z_inited", False):
            self._z_inited = True
            self._reset_axis_hysteresis("z")
            self._last_cmd_z = None

            self.cmd_vel.latch_axes_from_status(latch_x=True,latch_z=False,latch_angle=True)
            self._z_hold_x_mm = float(self.cmd_vel.target_l_mm)

            rospy.loginfo(f"[Z] 開始對齊 Z 軸，鎖定 X={self._z_hold_x_mm:.1f}mm")

        z_tol_mm = max(0.0, float(self.Subscriber.z_tolerance_mm))
        stable_time_sec = max(0.0,float(self.Subscriber.zx_stable_time_sec))

        raw_rel_z_mm = float(self.Subscriber.marker_2d_pose_z) * 1000.0
        cur_h = float(st.z_pos)

        # 視覺方向設定只影響移動方向，不影響容許帶判斷。
        rel_z_mm = (
            -raw_rel_z_mm
            if self._get_visual_sign_invert("Z")
            else raw_rel_z_mm
        )

        rospy.loginfo_throttle(
            0.5,
            f"[Z] raw_err={raw_rel_z_mm:.1f}mm, cmd_err={rel_z_mm:.1f}mm, "
            f"tol={z_tol_mm:.1f}mm, cur_z={cur_h:.1f}mm, "
            f"cmd_inv={self._get_axis_invert('Z')}, "
            f"vis_inv={self._get_visual_sign_invert('Z')}"
        )

        now = time.monotonic()

        hold_state = self._axis_hysteresis_hold('z', raw_rel_z_mm, z_tol_mm, now)
        if hold_state == 'DONE':
            rospy.loginfo(f'[Z] SUCCESS：內部目標帶穩定，嚴格上限 ±{z_tol_mm:.1f}mm')
            self._soft_stop_arm()
            self._z_inited = False
            self._reset_axis_hysteresis('z')
            self._z_hyst_stable_paused = False
            self._last_cmd_z = None
            return True
        if hold_state == 'HOLD':
            return False

        # ------------------------------------------------------------
        # 2. 尚未進入容許帶：採小步限幅部署
        #    rel_z > 0 時，預設往 logical Z 負方向修正。
        # ------------------------------------------------------------
        tgt_h, step = self._make_limited_axis_target(
            "Z",
            cur_h,
            rel_z_mm,
            sign_positive_err_to_positive_target=False
        )

        # 整數 mm 控制器 + 1 mm 到位容許值：1 mm 指令會被 DeadMoveZ 當成已完成。
        # 僅在確實需校正時，使用最小可執行的整數步距；仍受既有步距/行程限制。
        motion_tol = float(self.Subscriber.axis_motion_tolerance_mm)
        if abs(tgt_h - cur_h) <= motion_tol + 0.5:
            _, step_max, _ = self._get_axis_step_params('Z')
            executable = math.floor(motion_tol + 0.5) + 1.0
            if executable <= min(step_max, abs(rel_z_mm)):
                lo, hi = self._axis_limits('Z')
                tgt_h = self._saturate(cur_h - math.copysign(executable, rel_z_mm), lo, hi)
                step = abs(tgt_h - cur_h)
        rospy.loginfo_throttle(
            0.5,
            f"[Z] step={step:.1f}mm, logical_target={tgt_h:.1f}mm, "
            f"cur={cur_h:.1f}mm, speed={speed}"
        )

        self.DeadMoveZ(
            tgt_h,
            z_tolerance=float(self.Subscriber.axis_motion_tolerance_mm),
            speed=speed
        )

        return False

    def fnControlArmBasedOnFruitX(self, speed=800):
        """
        X 軸視覺對位。

        完成條件：
1. 進入內縮目標帶後停機（禁止後退時，負誤差仍用原嚴格容許帶）。
2. 連續維持 zx_stable_time_sec 秒在內帶才完成。
3. 內帶外停止計時，持續超標才恢復小步修正。

        circular_saw_allow_retract=False 時：
        若已經超過目標且超出容許帶，立即停止、記錄超過量並直接完成；
        後續盲伸距離會扣除該超過量，不執行反向收回。
        """
        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logwarn_throttle(1.0, "X: 尚未接收到手臂狀態")
            return False

        if not self.Subscriber.arm_feedback_fresh():
            self.cmd_vel.fnCircularStop()
            self._reset_axis_hysteresis('x')
            return False

        if not self.TFConfidence():
            # 視覺信心不足時，不允許沿用舊命令繼續前進。
            self._soft_stop_arm()
            self._reset_axis_hysteresis("x")
            self._last_cmd_x = None
            return False

        if not getattr(self, "_x_inited", False):
            self._x_inited = True
            self._reset_axis_hysteresis("x")
            self._last_cmd_x = None
            self.x_overshoot_mm = 0.0

            self.cmd_vel._init_targets_from_status_once()

            # 鎖定 Z 階段最後下達的目標，X 階段不可再用 Z 回授覆寫。
            self._x_hold_z_mm = float(self.cmd_vel.target_h_mm)
            self.cmd_vel.target_h_mm = self._x_hold_z_mm

            rospy.loginfo(f"[X] 開始對齊 X 軸，鎖定最後 Z 命令={self._x_hold_z_mm:.1f}mm, 目前 Z 回授={float(st.z_pos):.1f}mm")

        x_tol_mm = max(0.0, float(self.Subscriber.x_tolerance_mm))
        stable_time_sec = max(0.0,float(self.Subscriber.zx_stable_time_sec))

        x_stop_m = float(self.Subscriber.x_circular_saw_target)
        allow_retract = bool(self.Subscriber.circular_saw_allow_retract)

        fruit_x_m = float(self.Subscriber.marker_2d_pose_x)
        cur_l = float(st.x_pos)

        # 正值：目標仍然太遠；負值：已經比停止距離更近。
        raw_err_mm = (fruit_x_m - x_stop_m) * 1000.0

        # 視覺方向設定只影響移動方向，不影響容許帶判斷。
        rel_x_mm = (
            -raw_err_mm
            if self._get_visual_sign_invert("X")
            else raw_err_mm
        )

        rospy.loginfo_throttle(
            0.5,
            f"[X] fruit_x={fruit_x_m:.3f}m, stop={x_stop_m:.3f}m, "
            f"raw_err={raw_err_mm:.1f}mm, cmd_err={rel_x_mm:.1f}mm, "
            f"tol={x_tol_mm:.1f}mm, cur_x={cur_l:.1f}mm, "
            f"allow_retract={allow_retract}, "
            f"cmd_inv={self._get_axis_invert('X')}, "
            f"vis_inv={self._get_visual_sign_invert('X')}"
        )

        now = time.monotonic()

        hold_state = self._axis_hysteresis_hold('x', raw_err_mm, x_tol_mm, now)
        if hold_state == 'DONE':
            self.x_overshoot_mm = max(0.0, -raw_err_mm)
            rospy.loginfo(f'[X] SUCCESS：內部目標帶穩定，嚴格上限 ±{x_tol_mm:.1f}mm；'
                          f'overshoot={self.x_overshoot_mm:.1f}mm')
            self._soft_stop_arm()
            self._x_inited = False
            self._reset_axis_hysteresis('x')
            self._x_hyst_stable_paused = False
            self._last_cmd_x = None
            return True
        if hold_state == 'HOLD':
            return False

        # 目標在相機後方屬於異常資料，不可直接判定完成。
        if fruit_x_m < 0.0:
            self._soft_stop_arm()
            self._last_cmd_x = None
            rospy.logwarn_throttle(
                1.0,
                f"[X] fruit_x={fruit_x_m:.3f}m < 0，立即停止並等待有效姿態。"
            )
            return False

        # 已超過停止距離且超出容許帶；若禁止反向修正：
        # 1. 立即停止。
        # 2. 鎖定目前超過量。
        # 3. 只結束 X 校正階段，必須經後續 verify_XZ 驗證；
        #    若超伸仍大於容許值且不允許後退，verify_XZ 會 ABORT，絕不開鋸。
        # 4. 只有 verify_XZ 通過後，盲伸才會扣除已記錄的超過量。
        if raw_err_mm < -x_tol_mm and not allow_retract:
            self._soft_stop_arm()
            self.x_overshoot_mm = max(0.0, -raw_err_mm)

            configured_blind_mm = abs(
                float(self.Subscriber.circular_saw_blind_extend_length)
            )
            effective_blind_mm = max(
                0.0,
                configured_blind_mm - self.x_overshoot_mm
            )

            rospy.logwarn(
                f"[X OVERSHOOT] 已超過停止距離 "
                f"{self.x_overshoot_mm:.1f}mm，且不允許後退。"
                f"記錄超過量並退出 X 校正；後續二次驗證可能拒絕；"
                f"後續盲伸 {configured_blind_mm:.1f} - "
                f"{self.x_overshoot_mm:.1f} = "
                f"{effective_blind_mm:.1f}mm。"
            )

            self._x_inited = False
            self._reset_axis_hysteresis("x")
            self._last_cmd_x = None
            return True

        # ------------------------------------------------------------
        # 2. 尚未進入容許帶：採小步限幅部署
        #    raw_err > 0 時，預設增加 logical X。
        # ------------------------------------------------------------
        tgt_l, step = self._make_limited_axis_target(
            "X",
            cur_l,
            rel_x_mm,
            sign_positive_err_to_positive_target=True
        )

        rospy.loginfo_throttle(
            0.5,
            f"[X] step={step:.1f}mm, logical_target={tgt_l:.1f}mm, "
            f"cur={cur_l:.1f}mm, speed={speed}"
        )

        self.DeadMoveX(
            tgt_l,
            x_tolerance=float(self.Subscriber.axis_motion_tolerance_mm),
            speed=speed
        )

        return False

    # ==================== V2.6 近距離視覺對位 ====================
    def begin_close_approach(self):
        s = self.Subscriber
        if not s.arm_feedback_fresh() or not self.pre_cut_gate_is_valid():
            return False
        # 這版採用原始動態 TF 定義：X 增加向前、Z 增加向下。
        # 舊版反向映射會連帶影響保持軸，未驗證的反向設定不可進入新流程。
        if any((s.x_cmd_invert, s.z_cmd_invert, s.x_visual_sign_invert, s.z_visual_sign_invert)):
            rospy.logerr('[V26 CLOSE] requires calibrated forward-X / downward-Z axes (no inversion)')
            return False
        values = (s.close_depth_m, s.close_depth_band_m, s.close_center_tol_mm,
                  s.close_step_mm, s.close_stage_timeout_sec, s.close_cut_extra_mm)
        if (not all(math.isfinite(v) for v in values) or s.close_depth_m < 0.10 or
                s.close_depth_band_m <= 0 or s.close_center_tol_mm <= 0 or
                not 0.0 < s.close_step_mm <= 10.0 or s.close_stage_timeout_sec <= 0 or
                s.close_cut_extra_mm < 0):
            rospy.logerr('[V26 CLOSE] invalid close parameters')
            return False
        # close_step_mm applies only to camera-guided, motor-off approach.
        # Live-cut permission is evaluated separately after height restoration.
        # Verify actual motor feedback before entering either approach phase.
        if abs(float(s.circular_saw_state.saw_speed)) > 5.0:
            rospy.logerr('[V26 CLOSE] saw must be stopped before visual approach')
            return False
        rospy.loginfo('[V26 CLOSE CONFIG] motor-off visual step cap=%.1fmm; live_cut=%s',
                      s.close_step_mm, s.close_enable_live_cut)
        kind = s.sub_detectionConfidence.tag
        if kind not in ('fruit', 'frond'):
            return False
        try:
            self.close_offset = s.close_saw_offset()
        except Exception as exc:
            rospy.logerr('[V26 CLOSE] invalid camera/saw TF: %s', exc)
            return False
        st = s.circular_saw_state
        self.close_kind = kind
        self.close_original_z = float(st.z_pos)
        self.close_original_x = float(st.x_pos)
        self.close_angle = float(st.angle)
        self.close_pending = None
        self.close_good = []
        self.close_anchor = None
        self.close_plan = None
        self.close_restored = False
        self.close_restore_hold_since = None
        self.close_restore_feedback_wall = None
        self.close_after_stamp = rospy.Time.now().to_sec()
        self.close_last_stamp = 0.0
        self.close_recovering = False
        self.close_recovery_stamps = []
        self.close_lateral_wait_since = None
        self.close_lateral_initial = True
        self.close_y_reference = None
        # Only motor-off diagnostics may use the separate approach envelope.
        self.close_y_diagnostic = not bool(s.close_enable_live_cut)
        self._last_cmd_x = self._last_cmd_z = None
        self.CircularStop()
        self.cmd_vel.fnStopVehicle()
        rospy.loginfo('[V26 CLOSE START] kind=%s X=%.1f Z=%.1fmm angle=%.1fdeg',
                      kind, self.close_original_x, self.close_original_z, self.close_angle)
        return True

    def _close_abort(self, reason):
        self.CircularStop()
        self.cmd_vel.fnStopVehicle()
        self.close_pending = None
        self.close_plan = None
        rospy.logerr('[V26 CLOSE ABORT] %s', reason)
        return 'ABORT'

    def _close_stop_pending(self):
        self.CircularStop()
        self.close_pending = None
        self._last_cmd_x = self._last_cmd_z = None
        self.close_after_stamp = rospy.Time.now().to_sec()
        self.close_good = []
        self.close_anchor = None

    def _close_send(self, axis, target):
        if axis == 'Z':
            self.cmd_vel.fnSawUpDown(target, speed=800)
        else:
            self.cmd_vel.fnSawForwardBackward(target, speed=800)

    def _close_start_step(self, axis, delta, st):
        cur = float(st.z_pos if axis == 'Z' else st.x_pos)
        target = float(int(round(cur + delta)))
        lo, hi = self._axis_limits(axis)
        if (target < lo or target > hi or abs(target - cur) < 0.5 or
                (axis == 'Z' and target < self.close_original_z - 1.0) or
                (axis == 'X' and target < cur)):
            return self._close_abort('step exceeds calibrated travel/direction')
        # 每個小步只在上一個小步停止且取得新觀測後下達；保持軸以實際回授鎖定。
        if not self.cmd_vel.latch_axes_from_status():
            return self._close_abort('cannot latch arm feedback')
        self.close_good = []
        self.close_anchor = None
        now = time.monotonic()
        other = float(st.x_pos if axis == 'Z' else st.z_pos)
        self.close_pending = [axis, target, other, now, now]
        self._close_send(axis, target)
        rospy.loginfo('[V26 CLOSE STEP] %s %.1f -> %.1fmm', axis, cur, target)
        return 'WAIT'

    @staticmethod
    def _close_adaptive_step(error_mm, cap_mm):
        # 原有 0.5 增益；遠處可用設定上限、接近目標自動縮小。
        return math.copysign(min(cap_mm, max(1.0, abs(error_mm) * 0.5)), error_mm)

    def step_close_approach(self, center_only):
        """CENTER: 下降使切割點到光軸；APPROACH: 保持可見、逐步前進，取得新鮮深度。"""
        s = self.Subscriber
        if not s.arm_feedback_fresh():
            return self._close_abort('arm feedback missing/stale')
        st = s.circular_saw_state
        if (abs(float(st.saw_speed)) > 5.0 or abs(float(st.angle) - self.close_angle) > 1.0 or
                not self._axis_limits('X')[0] <= float(st.x_pos) <= self._axis_limits('X')[1] or
                not self._axis_limits('Z')[0] <= float(st.z_pos) <= self._axis_limits('Z')[1]):
            return self._close_abort('arm feedback outside safe bounds or saw running')
        if s.sub_detectionConfidence.tag != self.close_kind:
            return self._close_abort('target kind changed')
        if self.close_lateral_wait_since is not None and time.monotonic() - self.close_lateral_wait_since >= 5.0:
            return self._close_abort('persistent lateral misalignment; re-park from safe arm position before retrying')
        sample = s.close_sample(self.close_kind)
        if sample is None:
            if not self.close_recovering:
                self.close_after_stamp = rospy.Time.now().to_sec()
            self.close_recovering = True
            self.close_recovery_stamps = []
            if self.close_pending is not None:
                self._close_stop_pending()
            else:
                self.CircularStop()
                self.close_good = []
                self.close_anchor = None
            rospy.logwarn_throttle(1.0, '[V26 CLOSE WAIT] fresh locked cut-point measurement unavailable')
            return 'WAIT'
        stamp, (px, py, pz) = sample
        lower = s.close_depth_m
        upper = lower + s.close_depth_band_m
        if pz < lower:
            return self._close_abort('measured camera depth below close minimum')
        # 左右偏差仍須維持原始 parking 的容許帶，不因靠近而強制通過。
        cfg = s._get_target_config()
        if cfg[0] != self.close_kind:
            return self._close_abort('target configuration changed')
        lateral = px - self.close_offset[0] + cfg[5]
        lateral_limit = float(s.camera_horizon_alignment_threshold)
        if not math.isfinite(lateral) or not math.isfinite(lateral_limit) or lateral_limit <= 0.0:
            return self._close_abort('invalid lateral measurement/limit')
        # Initial start and recovery require margin; active motion retains the hard limit.
        lateral_restart = 0.75 * lateral_limit
        # First raw observation anchors the diagnostic to the actual camera frame.
        # Live mode keeps the original hard absolute bound throughout.
        diagnostic = self.close_y_diagnostic and not bool(s.close_enable_live_cut)
        active_limit = lateral_limit * (1.5 if diagnostic and not center_only else 1.0)
        lateral_gate = lateral_restart if (self.close_lateral_initial or self.close_lateral_wait_since is not None) else active_limit
        reference = self.close_y_reference
        drift = 0.0 if reference is None else lateral - reference
        if abs(lateral) > lateral_gate or (diagnostic and abs(drift) > 1.5*lateral_limit):
            if self.close_lateral_wait_since is None:
                self.close_lateral_wait_since = time.monotonic()
            if not self.close_recovering:
                self.close_after_stamp = rospy.Time.now().to_sec()
            self.close_recovering = True
            self.close_recovery_stamps = []
            if self.close_pending is not None:
                self._close_stop_pending()
            else:
                self.CircularStop()
                self.close_good = []
                self.close_anchor = None
            rospy.logwarn_throttle(1.0, '[V26 CLOSE WAIT] lateral error %.1fmm; gate %.1fmm, hard %.1fmm', 1000*lateral, 1000*lateral_gate, 1000*active_limit)
            return 'WAIT'
        if self.close_pending is not None:
            axis, target, other, issued, sent = self.close_pending
            cur = float(st.z_pos if axis == 'Z' else st.x_pos)
            hold = float(st.x_pos if axis == 'Z' else st.z_pos)
            tol = max(1.0, float(s.axis_motion_tolerance_mm))
            if abs(hold - other) > tol:
                return self._close_abort('non-commanded axis moved')
            if abs(cur - target) <= tol:
                self._close_stop_pending()
                return 'WAIT'
            now = time.monotonic()
            if now - issued > 5.0:
                return self._close_abort('small step feedback timeout')
            if now - sent >= float(s.axis_cmd_resend_sec):
                self._close_send(axis, target)
                self.close_pending[4] = now
            return 'WAIT'
        if stamp <= max(self.close_after_stamp, self.close_last_stamp):
            return 'WAIT'
        # 真正失效後先靜止重獲連續新鮮量測，避免一張有效影像就再次起步。
        # 不改動深度、左右位置、手臂回授等安全門檻。
        if self.close_recovering:
            history = self.close_recovery_stamps
            if not history or stamp > history[-1]:
                history.append(stamp)
            self.close_recovery_stamps = history[-8:]
            if len(history) < 3 or history[-1] - history[0] < 0.12:
                rospy.loginfo_throttle(0.5, '[V26 CLOSE RECOVER] waiting for stable new observations: %d', len(history))
                return 'WAIT'
            self.close_recovering = False
            self.close_recovery_stamps = []
            rospy.loginfo('[V26 CLOSE RECOVER] fresh measurements restored')
        self.close_lateral_wait_since = None
        self.close_lateral_initial = False
        if self.close_y_reference is None:
            self.close_y_reference = lateral
            rospy.loginfo('[V26 Y REFERENCE] raw=%+.1fmm diagnostic=%s', 1000*lateral, diagnostic)
        rospy.loginfo_throttle(0.5, '[V26 Y MONITOR] absolute=%+.1fmm drift=%+.1fmm diagnostic=%s',
                               1000*lateral, 1000*(lateral-self.close_y_reference), diagnostic)
        self.close_last_stamp = stamp
        center_mm = py * 1000.0
        rospy.loginfo_throttle(0.5, '[V26 CLOSE] camera depth=%.1fmm centerY=%+.1fmm X=%.1f Z=%.1fmm',
                               pz * 1000.0, center_mm, float(st.x_pos), float(st.z_pos))
        if abs(center_mm) > s.close_center_tol_mm:
            delta = self._close_adaptive_step(center_mm, s.close_step_mm)
            return self._close_start_step('Z', delta, st)
        if not center_only and pz > upper:
            # 目標設在有效深度區間的中間，避免指令一步跨過 0.10m 下限。
            delta = self._close_adaptive_step((pz - (lower + 0.5 * s.close_depth_band_m)) * 1000.0, s.close_step_mm)
            return self._close_start_step('X', delta, st)
        # 靜止後至少 3 個不同 RGB-D 時戳，跨度 >= 0.3s；不重用同一張圖計數。
        xz = (float(st.x_pos), float(st.z_pos))
        if self.close_anchor is None or max(abs(a-b) for a,b in zip(xz, self.close_anchor)) > max(1.0, float(s.axis_motion_tolerance_mm)):
            self.close_anchor = xz
            self.close_good = []
        self.close_good.append((stamp, pz))
        self.close_good = self.close_good[-32:]
        if len(self.close_good) < 3 or self.close_good[-1][0] - self.close_good[0][0] < 0.3:
            return 'WAIT'
        if center_only:
            self.close_good = []
            self.close_anchor = None
            self.close_after_stamp = stamp
            rospy.loginfo('[V26 CENTERED] actual lowering=%.1fmm', xz[1] - self.close_original_z)
            return 'CENTERED'
        if abs(lateral) > lateral_limit:
            return self._close_abort("diagnostic reached depth but lateral exceeds cutting limit; no cut plan")
        # 最後量測的近距離深度中位數：相機深度 != 鋸片距離。
        depth = float(statistics.median(z for _, z in self.close_good))
        extra = (depth - self.close_offset[2] + cfg[4]) * 1000.0 + s.close_cut_extra_mm
        final_x = float(int(round(xz[0] + extra)))
        lo, hi = self._axis_limits('X')
        if (not lower <= depth <= upper or not math.isfinite(extra) or extra <= 0.0 or
                not lo <= final_x <= hi or final_x <= xz[0] or xz[1] < self.close_original_z - 1.0):
            return self._close_abort('final depth / restoration / travel invalid; no cut plan')
        self.CircularStop()
        self.close_plan = dict(kind=self.close_kind, camera_depth_m=depth,
                               near_x=xz[0], near_z=xz[1], original_z=self.close_original_z,
                               drop_mm=xz[1]-self.close_original_z, final_x=final_x, angle=self.close_angle)
        self._last_cmd_z = self._last_cmd_x = None
        rospy.logwarn('[V26 CLOSE PLAN] camera=%.1fmm saw_offset=%.1fmm x_comp=%+.1fmm drop=%.1fmm restore_Z=%.1fmm final_X=%.1fmm',
                      1000*depth, 1000*self.close_offset[2], 1000*cfg[4],
                      self.close_plan['drop_mm'], self.close_original_z, final_x)
        return 'READY'

    def restore_close_height(self):
        s, plan = self.Subscriber, getattr(self, 'close_plan', None)
        if plan is None or not s.arm_feedback_fresh():
            return self._close_abort('restore without plan or fresh feedback')
        st = s.circular_saw_state
        if (abs(float(st.x_pos) - plan['near_x']) > max(1.0, float(s.axis_motion_tolerance_mm)) or
                abs(float(st.angle)-plan['angle']) > 1.0 or abs(float(st.saw_speed)) > 5.0):
            return self._close_abort('restore X/angle drift or saw not stopped')
        tol = max(1.0, float(s.axis_motion_tolerance_mm))
        if abs(float(st.z_pos)-plan['original_z']) > tol:
            self.close_restore_hold_since = None
            self.close_restore_feedback_wall = None
            self.DeadMoveZ(plan['original_z'], z_tolerance=tol, speed=800)
            return 'WAIT'
        if self.close_restore_hold_since is None:
            self.CircularStop()
            self._last_cmd_z = None
            self.close_restore_hold_since = time.monotonic()
            self.close_restore_feedback_wall = s._arm_received_wall
            return 'WAIT'
        if (time.monotonic() - self.close_restore_hold_since < 0.3 or
                s._arm_received_wall <= self.close_restore_feedback_wall):
            return 'WAIT'
        self.CircularStop()
        self.close_restored = True
        rospy.loginfo('[V26 RESTORE Z] actual=%.1fmm target=%.1fmm', float(st.z_pos), plan['original_z'])
        return 'READY'

    def close_plan_gate(self, saw_off=True):
        s, p = self.Subscriber, getattr(self, 'close_plan', None)
        if not p or not self.close_restored or not s.arm_feedback_fresh():
            return False
        st = s.circular_saw_state
        tol = max(1.0, float(s.axis_motion_tolerance_mm))
        return (abs(float(st.x_pos)-p['near_x']) <= tol and
                abs(float(st.z_pos)-p['original_z']) <= tol and
                abs(float(st.angle)-p['angle']) <= 1.0 and
                (not saw_off or abs(float(st.saw_speed)) <= 5.0) and
                self._axis_limits('X')[0] <= p['final_x'] <= self._axis_limits('X')[1])

    def close_blind_extend(self):
        s, p = self.Subscriber, getattr(self, 'close_plan', None)
        if not p or not self.close_restored or not s.close_enable_live_cut or not s.arm_feedback_fresh():
            return self._close_abort('blind extension without validated plan/live permission')
        st = s.circular_saw_state
        tol = max(1.0, float(s.axis_motion_tolerance_mm))
        if (abs(float(st.z_pos)-p['original_z']) > tol or abs(float(st.angle)-p['angle']) > 1.0 or
                not p['near_x']-tol <= float(st.x_pos) <= p['final_x']+tol):
            return self._close_abort('blind extension feedback violates frozen plan')
        if self.DeadMoveX(p['final_x'], x_tolerance=tol, speed=800):
            rospy.loginfo('[V26 BLIND DONE] X=%.1fmm frozen_target=%.1fmm', float(st.x_pos), p['final_x'])
            return 'READY'
        return 'WAIT'

    def fnBlindExtendArm(self, speed=2000):
        """
        盲伸，非阻塞。

        流程：
1. 讀取 X 視覺對位鎖定的 x_overshoot_mm。
2. 有效盲伸量 = max(0, circular_saw_blind_extend_length - x_overshoot_mm)。
3. 第一次呼叫時，鎖定 target = 目前 x_pos + 有效盲伸量。
4. 後續每次呼叫都朝同一個 target 前進。
5. 到達 target 後回傳 True。
6. 完成後清除內部狀態，避免下次流程誤用。

        重要修正：
- 第一次進入盲伸階段時，必須清除 _last_cmd_x。
- 因為上一階段 X 視覺對位可能留下 _last_cmd_x，
        會讓 _dead_move_axis() 誤判舊命令還在執行，
        導致盲伸 DeadMoveX() 不發布新的 /cmd_circular_saw。
        """
        # 若本輪已經完成盲伸，直接回 True
        if getattr(self, "blind_extend_completed", False):
            return True

        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logerr_throttle(1.0, "fnBlindExtendArm: 尚未取得 arm 狀態")
            return False

        L_MIN = float(self.Subscriber.circular_saw_min_length)
        L_MAX = float(self.Subscriber.circular_saw_max_length)

        configured_extra_mm = abs(
            float(self.Subscriber.circular_saw_blind_extend_length)
        )
        overshoot_mm = max(
            0.0,
            float(getattr(self, "x_overshoot_mm", 0.0))
        )
        effective_extra_mm = max(
            0.0,
            configured_extra_mm - overshoot_mm
        )

        # ------------------------------------------------------------
        # 第一次進入盲伸階段：鎖定補償後目標，只算一次
        # ------------------------------------------------------------
        if not hasattr(self, "_blind_extend_target"):
            cur_l0 = float(st.x_pos)

            # 正值代表往前盲伸；超過量只會減少盲伸，不允許變成反向收回。
            raw_tgt = cur_l0 + effective_extra_mm
            self._blind_extend_target = self._saturate(raw_tgt, L_MIN, L_MAX)
            self._blind_extend_effective_extra_mm = effective_extra_mm

            # 關鍵修正：
            # 新 motion phase 開始，不能沿用視覺 X 對位留下的 _last_cmd_x
            self._last_cmd_x = None

            rospy.loginfo(
                f"BlindExtend(init): cur0={cur_l0:.1f}mm, "
                f"configured={configured_extra_mm:.1f}mm, "
                f"x_overshoot={overshoot_mm:.1f}mm, "
                f"effective={effective_extra_mm:.1f}mm "
                f"→ target={self._blind_extend_target:.1f}mm"
            )

        cur_l = float(st.x_pos)
        err = self._blind_extend_target - cur_l

        rospy.loginfo_throttle(
            0.5,
            f"[BlindExtend] cur={cur_l:.1f}mm, "
            f"target={self._blind_extend_target:.1f}mm, "
            f"err={err:.1f}mm, last_cmd_x={self._last_cmd_x}"
        )

        # ------------------------------------------------------------
        # 每次都朝同一個 target 前進
        # ------------------------------------------------------------
        done = self.DeadMoveX(
            self._blind_extend_target,
            x_tolerance=5.0,
            speed=speed
        )

        if done:
            rospy.loginfo(
                f"盲伸完成：到達 {self._blind_extend_target:.1f} mm"
            )

            self.blind_extend_completed = True

            # 清除 target，避免下一輪流程誤用
            if hasattr(self, "_blind_extend_target"):
                delattr(self, "_blind_extend_target")
            if hasattr(self, "_blind_extend_effective_extra_mm"):
                delattr(self, "_blind_extend_effective_extra_mm")

            # 清除 X 指令快取，讓下一階段可以正常發新命令
            self._last_cmd_x = None

            return True

        return False

    def _dead_rotate_angle(self, target_deg, tolerance_deg, speed=2000):
        """
        共用鋸片角度盲轉邏輯（一步到位、不變速）：
- target_deg: 目標角度 (deg)
- tolerance_deg: 容許誤差 (deg)
- 內部會使用 self._last_cmd_angle 避免重複下同一筆 command
        """
        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logwarn("ANGLE: 尚未接收到手臂狀態，等待中...")
            return False

        cur = float(st.angle)       # 目前鋸片角度 (deg)
        d = target_deg - cur

        # 1) 現在位置已經在目標附近 → 視為完成，送一次 Stop
        if abs(d) <= tolerance_deg:
            self._soft_stop_arm()
            self._last_cmd_angle = None
            return True

        last_cmd = self._last_cmd_angle
        MIN_CMD_DELTA = 1  # 目標角度與最後一次目標差 < 1deg 就不重發

        if last_cmd is not None:
            remaining_to_last = last_cmd - cur
            # 2a) 離上一個目標還很遠 → 認為上一筆命令還在執行，不要重發
            if abs(remaining_to_last) > tolerance_deg:
                return False

            # 2b) 已經快到上一個目標，且新目標跟上一個幾乎一樣 → 不必重發
            if abs(target_deg - last_cmd) < MIN_CMD_DELTA:
                return False

        # 3) 確定需要新目標 → 發 command
        self.cmd_vel.fnSawRotate(target_deg, speed=speed)
        self._last_cmd_angle = target_deg
        return False

    def DeadRotateAngle(self, target_angle, angle_tolerance=1.0, speed=2000):
        """
        一次性盲轉到指定角度：
- target_angle: 目標角度 (deg)
- angle_tolerance: 容許誤差 (deg)
        """
        C_MIN = float(self.Subscriber.circular_saw_min_angle)
        C_MAX = float(self.Subscriber.circular_saw_max_angle)
        target_angle = self._saturate(float(target_angle), C_MIN, C_MAX)

        return self._dead_rotate_angle(
            target_angle,
            angle_tolerance,
            speed=speed
        )

    def fnAlignSawToMarker(self, angle_tolerance=2.0, speed=2000):
        """
        讓鋸片角度與果串角度達成對齊
        """
        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logwarn_throttle(1.0, "ANGLE: 尚未接收到手臂狀態")
            return False
        if self.TFConfidence():
            if not getattr(self, "_align_saw_inited", False):
                self._align_saw_inited = True
                self._align_success_cnt = 0

                object_angle_rad = float(-self.Subscriber.green_line_angle_rad)
                object_angle_deg = math.degrees(object_angle_rad)
                C_MIN = float(self.Subscriber.circular_saw_min_angle)
                C_MAX = float(self.Subscriber.circular_saw_max_angle)
                self._align_target_angle = self._saturate(object_angle_deg, C_MIN, C_MAX)
                rospy.loginfo(f"[ANGLE] align saw to fruit: tilt={object_angle_deg:.2f}deg → target={self._align_target_angle:.2f}deg")

                self.cmd_vel.fnSawRotate(self._align_target_angle, speed=speed)
                return False 

            cur_angle = float(st.angle)
            self.err = self._align_target_angle - cur_angle
        else:
            return False
        if abs(self.err) <= angle_tolerance:
            self._align_success_cnt += 1
            if self._align_success_cnt >= 5:  
                rospy.loginfo(f"[ANGLE] SUCCESS cur={cur_angle:.2f}deg target={self._align_target_angle:.2f}deg")
                self._align_saw_inited = False
                return True
        else:
            self._align_success_cnt = 0

        return False
    def SawRunStop(self, saw_speed, speed=2000):
        """
        等待鋸片達到目標轉速 (非阻塞式，無超時)
        """
        st = self.Subscriber.circular_saw_state
        if st is None:
            rospy.logwarn_throttle(1.0, "Saw: 尚未接收到手臂狀態")
            return False
        if not getattr(self, "_saw_inited", False):
            self._saw_inited = True
            rospy.loginfo(f"[SAW] 設定鋸片目標轉速: {saw_speed}")

        self.cmd_vel.fnSawRunStop(saw_speed)

        if abs(float(st.saw_speed) - saw_speed) <= 5.0:
            self._saw_inited = False
            return True
        return False
    def CircularStop(self):
        self.cmd_vel.fnCircularStop()
        return True

    def TFConfidence(self):#判斷TF是否可信
        # rospy.loginfo('shelf_detection: {0}'.format(self.Subscriber.sub_detectionConfidence.shelf_detection))
        # rospy.loginfo('shelf_confidence: {0}'.format(self.Subscriber.sub_detectionConfidence.shelf_confidence))
        # rospy.loginfo('confidence_minimum: {0}'.format(self.Subscriber.confidence_minimum))
        if not self.Subscriber.vision_fresh() or self.Subscriber.sub_detectionConfidence.state != "STABLE":
            self._soft_stop_arm()
            self.wait_time = 0
            return False
        low = (not self.Subscriber.sub_detectionConfidence.pose_detection) or \
          (self.Subscriber.sub_detectionConfidence.pose_confidence < self.Subscriber.confidence_minimum)
        if low:
            self._soft_stop_arm()
            self.wait_time = 0
            return False
        if self.wait_time >= 10:
            return True
        else:
            self.wait_time += 1
            return False
class cmd_vel():
    def __init__(self, Subscriber):
        self.Subscriber = Subscriber
        self.pub_cmd_vel = self.Subscriber.pub_cmd_vel
        self.arm_control_pub = self.Subscriber.arm_control_pub
        self.front = False

        Z_MIN = float(self.Subscriber.circular_saw_min_height)
        L_MIN = float(self.Subscriber.circular_saw_min_length)

        self.target_h_mm = Z_MIN      # 目標高度
        self.target_l_mm = L_MIN      # 目標長度
        self._target_inited = False   # 是否已經從狀態初始化過

    def cmd_pub(self, twist):
        if not self.front:
            twist.linear.x = -twist.linear.x

        if twist.angular.z > 0.2:
            twist.angular.z =0.2
        elif twist.angular.z < -0.2:
            twist.angular.z =-0.2
        if twist.linear.x > 0 and twist.linear.x < 0.02:
            twist.linear.x =0.01
        elif twist.linear.x < 0 and twist.linear.x > -0.02:
            twist.linear.x =-0.01   

        if twist.linear.x > 0.2:
            twist.linear.x =0.2
        elif twist.linear.x < -0.2:
            twist.linear.x =-0.2                     
        if twist.angular.z > 0 and twist.angular.z < 0.09:
            twist.angular.z =0.1
        elif twist.angular.z < 0 and twist.angular.z > -0.09:
            twist.angular.z =-0.1
        self.pub_cmd_vel.publish(twist)

    def fnTurn(self, Kp=0.2, theta=0.):
        twist = Twist()
        twist.angular.z = Kp * theta
        self.cmd_pub(twist)

    def fnGoStraight(self, Kp=0.2, v=0.):
        twist = Twist()
        twist.linear.x = Kp * v

        self.cmd_pub(twist)

    def fnStopVehicle(self):
        """立即發布零速 Twist，停止底盤且覆蓋上一筆 parking 速度。"""
        self.pub_cmd_vel.publish(Twist())

    def fnGoBack(self):
        twist = Twist()
        twist.linear.x = -0.1
        twist.linear.y = 0
        twist.linear.z = 0
        twist.angular.x = 0
        twist.angular.y = 0
        twist.angular.z = 0

        self.cmd_pub(twist)

    def fnTrackMarker(self, theta, kp):
        twist = Twist()
        twist.linear.x = 0.05
        twist.linear.y = 0
        twist.linear.z = 0
        twist.angular.x = 0
        twist.angular.y = 0

        twist.angular.z = kp * theta
        self.cmd_pub(twist)

    def _saturate(self, v, lo, hi):
        return max(lo, min(hi, v))
    def latch_axes_from_status(self, latch_x=True, latch_z=True, latch_angle=True):
        """
        只在「控制階段切換」時，將指定軸的實際回授鎖成保持目標。
        重要：此函式不可在每一筆 X/Z 命令前重複呼叫，否則回授延遲、
        量化誤差或背隙會被反覆寫回絕對位置命令，造成非控制軸漂移。
        """
        self._init_targets_from_status_once()

        st = getattr(self.Subscriber, "circular_saw_state", None)
        if st is None:
            rospy.logwarn_throttle(1.0, "[ARM HOLD] 尚未取得手臂回授，無法鎖定軸位置")
            return False

        Z_MIN = float(self.Subscriber.circular_saw_min_height)
        Z_MAX = float(self.Subscriber.circular_saw_max_height)
        L_MIN = float(self.Subscriber.circular_saw_min_length)
        L_MAX = float(self.Subscriber.circular_saw_max_length)
        A_MIN = float(self.Subscriber.circular_saw_min_angle)
        A_MAX = float(self.Subscriber.circular_saw_max_angle)

        if latch_x:
            self.target_l_mm = float(int(round(self._saturate(float(st.x_pos), L_MIN, L_MAX))))
        if latch_z:
            self.target_h_mm = float(int(round(self._saturate(float(st.z_pos), Z_MIN, Z_MAX))))
        if latch_angle:
            self.target_angle = self._saturate(float(st.angle), A_MIN, A_MAX)

        rospy.loginfo(
            f"[ARM HOLD LATCH] X={self.target_l_mm:.1f}mm, "
            f"Z={self.target_h_mm:.1f}mm, angle={self.target_angle:.1f}deg, "
            f"latch_x={latch_x}, latch_z={latch_z}, latch_angle={latch_angle}"
        )
        return True

    def _init_targets_from_status_once(self):
        """
        第一次使用時，從 circular_saw_state 把實際位置抄成目標值，
        之後就都用 target_h_mm / target_l_mm 自己維護。
        """
        if self._target_inited:
            return

        Z_MIN = float(self.Subscriber.circular_saw_min_height)
        Z_MAX = float(self.Subscriber.circular_saw_max_height)
        L_MIN = float(self.Subscriber.circular_saw_min_length)
        L_MAX = float(self.Subscriber.circular_saw_max_length)
        Angle_MIN = float(self.Subscriber.circular_saw_min_angle)
        Angle_MAX = float(self.Subscriber.circular_saw_max_angle)
        saw_speed_max = float(self.Subscriber.circular_saw_max_saw_speed)

        st = getattr(self.Subscriber, "circular_saw_state", None)
        if st is not None:
            h = float(getattr(st, "z_pos", 0.0))        # Z 位置（mm，0..350）
            l = float(getattr(st, "x_pos", 0.0))        # X 位置（mm，0..400）
            angle = float(getattr(st, "angle", 0.0))        # 鋸片角度（deg）
            saw_speed = float(getattr(st, "saw_speed", 0.0))
            enable_motor1 = bool(getattr(st, "en1", False))
            enable_motor2 = bool(getattr(st, "en2", False))
            enable_motor3 = bool(getattr(st, "en3", False))
            voltage = float(getattr(st, "voltage", 0.0))
        else:
            # 沒有回報，就用安全預設值
            h = 0.0
            l = 0.0
            angle = 0.0
            saw_speed = 0.0
            enable_motor1 = False
            enable_motor2 = False
            enable_motor3 = False
            voltage = 0.0

        self.target_h_mm = self._saturate(h, Z_MIN, Z_MAX)
        self.target_l_mm = self._saturate(l, L_MIN, L_MAX)
        self.target_angle = self._saturate(angle, Angle_MIN, Angle_MAX)
        self.target_saw_speed = int(round(self._saturate(saw_speed, 0.0, float(saw_speed_max))))
        self.target_enable_motor1 = enable_motor1
        self.target_enable_motor2 = enable_motor2
        self.target_enable_motor3 = enable_motor3
        self.target_voltage = voltage

        self._target_inited = True

    def fnSawUpDown(self, target_mm, speed=2000):
        """只動 Z 軸"""
        self._init_targets_from_status_once()

        Z_MIN = float(self.Subscriber.circular_saw_min_height)
        Z_MAX = float(self.Subscriber.circular_saw_max_height)
        self.target_h_mm = float(int(round(self._saturate(float(target_mm), Z_MIN, Z_MAX))))

        msg = CircularSawCmd()
        msg.x_pos = int(round(self.target_l_mm))
        msg.z_pos = int(round(self.target_h_mm))
        msg.angle = float(self.target_angle)
        msg.x_speed = int(speed)
        msg.z_speed = int(speed)
        msg.saw_speed = int(self.target_saw_speed)
        msg.stop = False

        self.arm_control_pub.publish(msg)

        st = getattr(self.Subscriber, "circular_saw_state", None)
        if st is not None:
            z_feedback = float(st.z_pos)

            rospy.loginfo_throttle(0.5,f"[X ABS CMD] X_cmd={msg.x_pos}mm, Z_hold={msg.z_pos}mm, Z_feedback={z_feedback:.1f}mm, Z_track_err={z_feedback - float(msg.z_pos):+.1f}mm")

    def fnSawForwardBackward(self, target_mm, speed=2000):
        """只動 X 軸"""
        self._init_targets_from_status_once()

        L_MIN = float(self.Subscriber.circular_saw_min_length)
        L_MAX = float(self.Subscriber.circular_saw_max_length)
        self.target_l_mm = float(int(round(self._saturate(float(target_mm), L_MIN, L_MAX))))

        msg = CircularSawCmd()
        msg.x_pos = int(round(self.target_l_mm))
        msg.z_pos = int(round(self.target_h_mm))
        msg.angle = float(self.target_angle)
        msg.x_speed = int(speed)
        msg.z_speed = int(speed)
        msg.saw_speed = int(self.target_saw_speed)
        msg.stop = False

        self.arm_control_pub.publish(msg)

    def fnSawRotate(self, target_angle, speed=2000):
        """只轉角度；X/Z 沿用已鎖定的命令目標。"""
        self._init_targets_from_status_once()

        C_MIN = float(self.Subscriber.circular_saw_min_angle)
        C_MAX = float(self.Subscriber.circular_saw_max_angle)

        self.target_angle = self._saturate(float(target_angle),C_MIN,C_MAX)

        msg = CircularSawCmd()
        msg.x_pos = int(round(self.target_l_mm))
        msg.z_pos = int(round(self.target_h_mm))
        msg.angle = float(self.target_angle)

        msg.x_speed = int(speed)
        msg.z_speed = int(speed)
        msg.saw_speed = int(self.target_saw_speed)
        msg.stop = False

        self.arm_control_pub.publish(msg)

    def fnSawRunStop(self, saw_speed=0, speed=2000):
        """只控制鋸片轉速"""
        self._init_targets_from_status_once()

        S_MIN = 0
        S_MAX = float(self.Subscriber.circular_saw_max_saw_speed)
        self.target_saw_speed = self._saturate(int(saw_speed), S_MIN, S_MAX)

        msg = CircularSawCmd()
        msg.x_pos = int(round(self.target_l_mm))
        msg.z_pos = int(round(self.target_h_mm))
        msg.angle = float(self.target_angle)
        msg.x_speed = int(speed)
        msg.z_speed = int(speed)
        msg.saw_speed = int(self.target_saw_speed)
        msg.stop = False

        self.arm_control_pub.publish(msg)

    def fnPauseArm(self, speed=2000):
        """
        不再前進，把所有軸的目標鎖死在現在的物理位置
        保留當前鋸片轉速不變
        """
        self._init_targets_from_status_once()

        msg = CircularSawCmd()
        msg.x_pos = int(round(self.target_l_mm))
        msg.z_pos = int(round(self.target_h_mm))
        msg.angle = float(self.target_angle)
        msg.x_speed = int(speed)
        msg.z_speed = int(speed)
        msg.saw_speed = int(self.target_saw_speed)
        msg.stop = True

        self.arm_control_pub.publish(msg)

    def fnCircularStop(self):
        """
        全機強制停止：速度全歸零，鋸片轉速歸零，並且送出 stop = True 的強制切斷訊號。
        """
        self._init_targets_from_status_once()
        st = getattr(self.Subscriber, "circular_saw_state", None)
        if st is not None:
            self.target_l_mm = st.x_pos
            self.target_h_mm = st.z_pos
            self.target_angle = st.angle

        msg = CircularSawCmd()
        msg.x_pos = int(round(self.target_l_mm))
        msg.z_pos = int(round(self.target_h_mm))
        msg.angle = float(self.target_angle)
        msg.x_speed = 0
        msg.z_speed = 0
        msg.saw_speed = 0
        self.target_saw_speed = 0
        msg.stop = True

        self.arm_control_pub.publish(msg)
