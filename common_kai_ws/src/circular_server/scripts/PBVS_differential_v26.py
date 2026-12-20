# -*- coding: utf-8 -*-
import rospy
import time
import circular_server.msg
from enum import Enum
from PBVS_Action_differential_v26 import Action
# from forklift_msg.msg import meteorcar
ParkingCameraSequence = Enum( 'ParkingCameraSequence', \
                    'initial_marker \
                    move_nearby_parking_lot \
                    parking \
                    decide \
                    circular_saw_align_Z \
                    circular_saw_align_X \
                    circular_saw_verify_XZ \
                    circular_saw_center_camera \
                    circular_saw_close_approach \
                    circular_saw_restore_Z \
                    circular_saw_align_marker \
                    circular_saw_run \
                    circular_saw_stop \
                    circular_saw_dead_reckoning_extend \
                    circular_saw_home_length \
                    circular_saw_home_height \
                    circular_saw_reset_angle \
                    stop \
                    error')
FrontSequence = Enum( 'FrontSequence', \
                        'Front \
                        stop \
                        error')
TurnSequence = Enum( 'TurnSequence', \
                        'Turn \
                        stop \
                        error')
class PBVS():
    def __init__(self, _as, subscriber, mode):
        self._as = _as
        self._feedback = circular_server.msg.PBVSFoundationposeFeedback()
        self._result = circular_server.msg.PBVSFoundationposeResult()
        self.subscriber = subscriber
        self.command = mode.command
        self.layer_dist = mode.layer_dist
        self.check_wait_time = 0
        self.Action = Action(self.subscriber)

    def fruit_docking(self):
        current_sequence = ParkingCameraSequence.initial_marker.value
        self.subscriber.publish_display_phase('vision')

        # 每次進入一輪 fruit_docking 都重置 motion phase 狀態，
        # 避免上一輪採收留下 blind_extend_completed 或 _last_cmd_*，
        # 造成本輪盲伸 / 回原點命令不發布。
        self.Action.blind_extend_completed = False
        self.Action.x_overshoot_mm = 0.0
        if hasattr(self.Action, "_blind_extend_target"):
            delattr(self.Action, "_blind_extend_target")
        if hasattr(self.Action, "_blind_extend_effective_extra_mm"):
            delattr(self.Action, "_blind_extend_effective_extra_mm")

        # 二次校正只在鋸片未啟動前執行。
        self._verify_started_at = None
        self._verify_corrections = 0
        self._verify_last_tag = None
        self._precut_saw_gate_passed = False
        # 二次驗證：總預算跨 X/Z 返修保留；每次重進驗證另有獨立的等待上限。
        # 延長的是觀察/返修時間，不放寬任何 X/Z 位置、安全或鋸片啟動條件。
        self._verify_max_time_sec = max(1.0, float(rospy.get_param('~verify_total_timeout_sec', 90.0)))
        self._verify_entry_timeout_sec = max(1.0, float(rospy.get_param('~verify_entry_timeout_sec', 20.0)))
        self._verify_max_corrections = max(0, int(rospy.get_param('~verify_max_corrections', 4)))
        self._verify_entry_started_at = None
        self._verify_previous_sequence = None

        close_stages = {
            ParkingCameraSequence.circular_saw_center_camera.value,
            ParkingCameraSequence.circular_saw_close_approach.value,
            ParkingCameraSequence.circular_saw_restore_Z.value,
            ParkingCameraSequence.circular_saw_run.value,
            ParkingCameraSequence.circular_saw_dead_reckoning_extend.value,
            ParkingCameraSequence.circular_saw_stop.value,
            ParkingCameraSequence.circular_saw_home_length.value,
            ParkingCameraSequence.circular_saw_home_height.value,
            ParkingCameraSequence.circular_saw_reset_angle.value,
        }
        phase_started = time.monotonic()
        previous_sequence = None  # 用來記錄上一次的階段
        previous_state = None  # 用來記錄上一次的階段狀態
        previous_tag = None  # 用來記錄上一次的標籤
        # 哪些階段需要依賴視覺TF
        vision_required_sequences = [
            ParkingCameraSequence.initial_marker.value,
            ParkingCameraSequence.parking.value,
            ParkingCameraSequence.decide.value,
            ParkingCameraSequence.circular_saw_align_Z.value,
            ParkingCameraSequence.circular_saw_align_X.value,
            ParkingCameraSequence.circular_saw_align_marker.value,
            ParkingCameraSequence.circular_saw_verify_XZ.value
        ]
        while(not rospy.is_shutdown()):
            if self._as.is_preempt_requested():
                self.Action.CircularStop()
                self.Action.cmd_vel.fnStopVehicle()
                return False
            # 如果 current_sequence 發生變化，記錄 log
            if current_sequence != previous_sequence:
                phase_started = time.monotonic()
                rospy.loginfo('Current Sequence: {0}'.format(ParkingCameraSequence(current_sequence)))
                # 從校正階段回到驗證時：重新開始本輪靜止觀察，但不重置總預算和修正次數。
                if current_sequence == ParkingCameraSequence.circular_saw_verify_XZ.value:
                    self._verify_entry_started_at = None
                previous_sequence = current_sequence  # 更新 previous_sequence
                if current_sequence in (
                        ParkingCameraSequence.parking.value,
                        ParkingCameraSequence.decide.value,
                        ParkingCameraSequence.circular_saw_align_Z.value,
                        ParkingCameraSequence.circular_saw_align_X.value,
                        ParkingCameraSequence.circular_saw_verify_XZ.value,
                        ParkingCameraSequence.circular_saw_align_marker.value,
                        ParkingCameraSequence.circular_saw_center_camera.value,
                        ParkingCameraSequence.circular_saw_close_approach.value):
                    self.subscriber.publish_display_phase('servoing')
                elif current_sequence == ParkingCameraSequence.error.value:
                    self.subscriber.publish_display_phase('error')
            if self.subscriber.sub_detectionConfidence.state != previous_state or self.subscriber.sub_detectionConfidence.tag != previous_tag:
                rospy.loginfo('{1} State: {0}'.format(self.subscriber.sub_detectionConfidence.state, self.subscriber.sub_detectionConfidence.tag))
                previous_state = self.subscriber.sub_detectionConfidence.state  # 更新 previous_state
                previous_tag = self.subscriber.sub_detectionConfidence.tag  # 更新 previous_tag

            if current_sequence in close_stages:
                if (time.monotonic() - phase_started > self.subscriber.close_stage_timeout_sec or
                        not self.subscriber.arm_feedback_fresh()):
                    rospy.logerr('[V26] %s: %s; elapsed=%.1fs; stopping',
                                 ParkingCameraSequence(current_sequence).name,
                                 'stale arm feedback' if not self.subscriber.arm_feedback_fresh() else 'phase timeout',
                                 time.monotonic() - phase_started)
                    current_sequence = ParkingCameraSequence.error.value
                    continue
            if(current_sequence == ParkingCameraSequence.initial_marker.value):
                self.subscriber.fnDetectionAllowed(pose_detection=True, det_select_mode="nearest_depth")
                self.is_sequence_finished = self.Action.fnSeqMarkerDistanceValid()
                if self.is_sequence_finished == True:
                    current_sequence = ParkingCameraSequence.move_nearby_parking_lot.value
                    self.is_sequence_finished = False
            elif(current_sequence == ParkingCameraSequence.move_nearby_parking_lot.value):
                self.is_sequence_finished = self.Action.fnSeqMovingNearbyParkingLot(self.subscriber.camera_desired_dist_threshold)
                if self.is_sequence_finished == True:
                    current_sequence = ParkingCameraSequence.parking.value
                    self.is_sequence_finished = False
            elif(current_sequence == ParkingCameraSequence.parking.value):
                self.subscriber.fnDetectionAllowed(pose_detection=True, det_select_mode="nearest_depth")
                self.is_sequence_finished = self.Action.fnSeqParking(self.subscriber.camera_horizon_alignment_threshold, 0.1)
                if self.is_sequence_finished == True:
                    current_sequence = ParkingCameraSequence.decide.value
                    self.is_sequence_finished = False

            elif(current_sequence == ParkingCameraSequence.decide.value):
                decision = self.Action.fnSeqdecide(self.subscriber.camera_desired_dist_threshold, self.subscriber.camera_horizon_alignment_threshold)
                if decision is None:
                    self.Action.CircularStop()
                    self.Action.cmd_vel.fnStopVehicle()
                    rospy.sleep(0.05)
                    continue
                ok_all, dist_ok = decision
                if ok_all == True:
                    self.subscriber.fnDetectionAllowed(pose_detection=True, det_select_mode="middle")
                    current_sequence = ParkingCameraSequence.circular_saw_align_Z.value
                    self.is_sequence_finished = False
                    ok_all = False
                else:
                    current_sequence = (ParkingCameraSequence.parking.value if dist_ok else ParkingCameraSequence.move_nearby_parking_lot.value)
                    self.is_sequence_finished = False
                    dist_ok = False
                    ok_all = False

            elif(current_sequence == ParkingCameraSequence.circular_saw_align_Z.value):
                if not self.subscriber.update_target_from_tf():
                    self.is_sequence_finished = self.Action.CircularStop()
                    continue
                self.is_sequence_finished = self.Action.fnControlArmBasedOnFruitZ(speed=800)
                if self.is_sequence_finished:
                    current_sequence = ParkingCameraSequence.circular_saw_align_X.value
                    self.is_sequence_finished = False

            elif(current_sequence == ParkingCameraSequence.circular_saw_align_X.value):
                if not self.subscriber.update_target_from_tf():
                    self.is_sequence_finished = self.Action.CircularStop()
                    continue
                self.is_sequence_finished = self.Action.fnControlArmBasedOnFruitX(speed=800)
                if self.is_sequence_finished:
                    # X 首次完成後不能直接開鋸；先重新檢查 X/Z。
                    # 從驗證階段退回校正時，不重置驗證總時限與次數。
                    rospy.loginfo('[VERIFY XZ] 從 X 對位進入驗證；是否合格由即時 X/Z 誤差與靜止狀態決定')
                    current_sequence = ParkingCameraSequence.circular_saw_verify_XZ.value
                    self.is_sequence_finished = False

            elif current_sequence == ParkingCameraSequence.circular_saw_verify_XZ.value:
                now = time.monotonic()
                if self._verify_started_at is None:
                    self._verify_started_at = now
                    self._verify_last_tag = self.subscriber.sub_detectionConfidence.tag
                    rospy.logwarn('[VERIFY XZ] 開始本次切割前驗證；鋸片保持關閉')
                if self._verify_entry_started_at is None:
                    self._verify_entry_started_at = now
                    self.Action.reset_pre_cut_verification()
                    rospy.logwarn(
                        '[VERIFY XZ] 新一輪驗證：總上限=%.1fs、本輪上限=%.1fs、'
                        '已返修=%d/%d',
                        self._verify_max_time_sec, self._verify_entry_timeout_sec,
                        self._verify_corrections, self._verify_max_corrections)

                total_elapsed = now - self._verify_started_at
                entry_elapsed = now - self._verify_entry_started_at
                if total_elapsed > self._verify_max_time_sec:
                    rospy.logerr('[VERIFY XZ] 總驗證/返修時間超時 %.1f/%.1fs；禁止啟動鋸片',
                                 total_elapsed, self._verify_max_time_sec)
                    current_sequence = ParkingCameraSequence.error.value
                    continue
                if entry_elapsed > self._verify_entry_timeout_sec:
                    rospy.logerr('[VERIFY XZ] 本輪連續驗證超時 %.1f/%.1fs；禁止啟動鋸片',
                                 entry_elapsed, self._verify_entry_timeout_sec)
                    current_sequence = ParkingCameraSequence.error.value
                    continue

                if not self.subscriber.update_target_from_tf():
                    self.Action.reset_pre_cut_verification()
                    self.Action.CircularStop()
                    continue

                if self.subscriber.sub_detectionConfidence.tag != self._verify_last_tag:
                    rospy.logerr('[VERIFY XZ] 目標類別變更，禁止切割')
                    current_sequence = ParkingCameraSequence.error.value
                    continue

                result = self.Action.fnVerifyPreCutXZ()
                if result == 'OK':
                    if self.Action.begin_close_approach():
                        current_sequence = ParkingCameraSequence.circular_saw_center_camera.value
                    else:
                        rospy.logerr('[V26] close approach initialization rejected')
                        current_sequence = ParkingCameraSequence.error.value
                elif result in ('Z', 'X'):
                    self._verify_corrections += 1
                    if self._verify_corrections > self._verify_max_corrections:
                        rospy.logerr('[VERIFY XZ] 校正次數超過上限，禁止切割')
                        current_sequence = ParkingCameraSequence.error.value
                    elif result == 'Z':
                        rospy.logwarn('[VERIFY XZ] Z 超標，回到 Z 單軸小步校正')
                        current_sequence = ParkingCameraSequence.circular_saw_align_Z.value
                    else:
                        rospy.logwarn('[VERIFY XZ] X 超標，回到 X 單軸小步校正')
                        current_sequence = ParkingCameraSequence.circular_saw_align_X.value
                elif result == 'ABORT':
                    rospy.logerr('[VERIFY XZ] 不可安全修正（例如禁止後退且 X 超伸超過容許值），禁止切割')
                    current_sequence = ParkingCameraSequence.error.value
                # WAIT：繼續等待新觀測與穩定時間，不發出任何軸移動指令。
                # 本狀態不呼叫 fnDetectionAllowed()，所以必須主動限速，避免忙迴圈狂發停止命令。
                rospy.sleep(0.05)

            elif current_sequence == ParkingCameraSequence.circular_saw_align_marker.value:
                # 舊版未使用的捷徑不可繞過 V2.6 近距離驗證。
                current_sequence = ParkingCameraSequence.error.value

            elif current_sequence in (ParkingCameraSequence.circular_saw_center_camera.value,
                                      ParkingCameraSequence.circular_saw_close_approach.value):
                center = current_sequence == ParkingCameraSequence.circular_saw_center_camera.value
                result = self.Action.step_close_approach(center_only=center)
                if result == 'ABORT':
                    current_sequence = ParkingCameraSequence.error.value
                elif result == 'CENTERED' and center:
                    current_sequence = ParkingCameraSequence.circular_saw_close_approach.value
                elif result == 'READY' and not center:
                    # 凍結近距離量測及實際下降量後才關閉視覺。
                    self.subscriber.publish_display_phase('dead_reckoning', self.Action.close_kind)
                    self.subscriber.fnDetectionAllowed(False, 'middle')
                    current_sequence = ParkingCameraSequence.circular_saw_restore_Z.value
                rospy.sleep(0.05)

            elif current_sequence == ParkingCameraSequence.circular_saw_restore_Z.value:
                result = self.Action.restore_close_height()
                if result == 'ABORT':
                    current_sequence = ParkingCameraSequence.error.value
                elif result == 'READY':
                    if self.subscriber.close_enable_live_cut:
                        current_sequence = ParkingCameraSequence.circular_saw_run.value
                    else:
                        rospy.logwarn('[V26 DRY RUN] Z restored, saw/forward cut skipped; returning home')
                        current_sequence = ParkingCameraSequence.circular_saw_home_length.value
                rospy.sleep(0.05)

            elif current_sequence == ParkingCameraSequence.circular_saw_run.value:
                # 視覺已關閉；只能使用已凍結的計畫與新鮮手臂回授，禁止回用舊 TF。
                if (not self.subscriber.close_enable_live_cut or
                        not self.Action.close_plan_gate(saw_off=not self._precut_saw_gate_passed)):
                    rospy.logerr('[V26] frozen plan / restored position invalid; saw disabled')
                    current_sequence = ParkingCameraSequence.error.value
                    continue
                self._precut_saw_gate_passed = True
                if self.Action.SawRunStop(3000):
                    self.Action._last_cmd_x = None
                    current_sequence = ParkingCameraSequence.circular_saw_dead_reckoning_extend.value
                rospy.sleep(0.05)

            elif current_sequence == ParkingCameraSequence.circular_saw_dead_reckoning_extend.value:
                result = self.Action.close_blind_extend()
                if result == 'ABORT':
                    current_sequence = ParkingCameraSequence.error.value
                elif result == 'READY':
                    current_sequence = ParkingCameraSequence.circular_saw_stop.value
                rospy.sleep(0.05)
            elif(current_sequence == ParkingCameraSequence.circular_saw_stop.value):
                self.is_sequence_finished = self.Action.SawRunStop(0)  # 停止鋸片
                if self.is_sequence_finished:
                    current_sequence = ParkingCameraSequence.circular_saw_home_length.value  
                    self.is_sequence_finished = False
            elif(current_sequence == ParkingCameraSequence.circular_saw_home_length.value):
                self.is_sequence_finished = self.Action.DeadMoveX(self.subscriber.circular_saw_home_length)
                if self.is_sequence_finished:
                    current_sequence = ParkingCameraSequence.circular_saw_home_height.value  
                    self.is_sequence_finished = False

            elif(current_sequence == ParkingCameraSequence.circular_saw_home_height.value):
                self.is_sequence_finished = self.Action.DeadMoveZ(self.subscriber.circular_saw_home_height, z_tolerance=7.0)
                if self.is_sequence_finished:
                    current_sequence = ParkingCameraSequence.circular_saw_reset_angle.value
                    self.is_sequence_finished = False

            elif(current_sequence == ParkingCameraSequence.circular_saw_reset_angle.value):
                self.is_sequence_finished = self.Action.DeadRotateAngle(0.0, angle_tolerance=1.0, speed=800)
                if self.is_sequence_finished:
                    current_sequence = ParkingCameraSequence.stop.value  
                    self.is_sequence_finished = False

            elif current_sequence == ParkingCameraSequence.error.value:
                self.Action.CircularStop()
                self.Action.cmd_vel.fnStopVehicle()
                self.subscriber.fnDetectionAllowed(False, 'nearest_depth')
                rospy.logerr('[V26] docking failed; stopped; verify cause before restarting')
                return False

            elif(current_sequence == ParkingCameraSequence.stop.value):
                self.subscriber.fnDetectionAllowed(pose_detection=False, det_select_mode="nearest_depth")
                self.is_sequence_finished = self.Action.CircularStop()
                if self.check_wait_time > 15 :
                    self.check_wait_time = 0
                    return True
                else:
                    self.check_wait_time =self.check_wait_time +1
            else:
                rospy.logerr('Error: {0} does not exist'.format(current_sequence))
                self.is_sequence_finished = self.Action.CircularStop()
                self.subscriber.fnDetectionAllowed(pose_detection=False, det_select_mode="nearest_depth")
                if self.check_wait_time > 15 :
                    self.check_wait_time = 0
                    return
                else:
                    self.check_wait_time =self.check_wait_time +1
            if current_sequence in vision_required_sequences:
                success = self.subscriber.update_target_from_tf()
                if not success:
                    self.is_sequence_finished = self.Action.CircularStop()
                    self.Action.cmd_vel.fnStopVehicle()
                    rospy.sleep(0.05)
                    continue
            rospy.sleep(0.02)
        return False
    def odom_front(self):
        current_sequence = FrontSequence.Front.value
        previous_sequence = None  # 用來記錄上一次的階段

        while(not rospy.is_shutdown()):
            # 如果 current_sequence 發生變化，記錄 log
            if current_sequence != previous_sequence:
                rospy.loginfo('Current Sequence: {0}'.format(FrontSequence(current_sequence)))
                previous_sequence = current_sequence  # 更新 previous_sequence
            self.subscriber.fnDetectionAllowed(pose_detection=False, layer=self.layer_dist)

            if(current_sequence == FrontSequence.Front.value):
                self.is_sequence_finished = self.Action.fnseqDeadReckoning(-self.layer_dist)
                if self.is_sequence_finished == True:
                    current_sequence = FrontSequence.stop.value
                    self.is_sequence_finished = False

            elif(current_sequence == FrontSequence.stop.value):
                    if self.check_wait_time > 15 :
                        self.check_wait_time = 0
                        return
                    else:
                        self.check_wait_time =self.check_wait_time  +1
            else:
                rospy.loginfo('Error: {0} does not exist'.format(current_sequence))
                if self.check_wait_time > 15 :
                    self.check_wait_time = 0
                    return
                else:
                    self.check_wait_time =self.check_wait_time  +1
    def odom_turn(self):
        current_sequence = TurnSequence.Turn.value
        previous_sequence = None  # 用來記錄上一次的階段

        while(not rospy.is_shutdown()):
            # 如果 current_sequence 發生變化，記錄 log
            if current_sequence != previous_sequence:
                rospy.loginfo('Current Sequence: {0}'.format(TurnSequence(current_sequence)))
                previous_sequence = current_sequence  # 更新 previous_sequence
            self.subscriber.fnDetectionAllowed(pose_detection=False, layer=self.layer_dist)

            if(current_sequence == TurnSequence.Turn.value):
                self.is_sequence_finished = self.Action.fnseqDeadReckoningAngle(self.layer_dist)
                if self.is_sequence_finished == True:
                    current_sequence = TurnSequence.stop.value
                    self.is_sequence_finished = False
                elif(current_sequence == TurnSequence.stop.value):
                    if self.check_wait_time > 15 :
                        self.check_wait_time = 0
                        return
                    else:
                        self.check_wait_time =self.check_wait_time  +1
            else:
                rospy.loginfo('Error: {0} does not exist'.format(current_sequence))
                if self.check_wait_time > 15 :
                    self.check_wait_time = 0
                    return
                else:
                    self.check_wait_time =self.check_wait_time  +1
