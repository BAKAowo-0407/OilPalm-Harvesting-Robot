# -*- coding: utf-8 -*-
import rospy
import math
import forklift_server.msg
from enum import Enum
from PBVS_Action_minicar import Action

class PBVS(): 
    ParkingSequence = Enum( 'ParkingSequence', \
                            'init_fork \
                            coarse_search \
                            coarse_center_1 \
                            coarse_theta \
                            coarse_center_2 \
                            approach_turn_right \
                            approach_forward \
                            approach_turn_left \
                            fine_search \
                            fine_memorize \
                            fine_blind_theta \
                            fine_visual_theta \
                            fine_mem_center \
                            fine_visual_center \
                            fine_reverify_theta \
                            creep_evaluate \
                            creep_turn_1 \
                            creep_move_1 \
                            creep_turn_2 \
                            creep_move_2 \
                            creep_visual_theta \
                            creep_visual_center \
                            creep_rescue_backward \
                            retreat_turn_left \
                            retreat_forward \
                            retreat_turn_right \
                            stop')

    def __init__(self, _as, subscriber, mode):
        self._as = _as
        self._feedback = forklift_server.msg.PBVSFeedback()
        self._result = forklift_server.msg.PBVSResult()
        self.subscriber = subscriber
        self.mode = mode.command
        self.layer = mode.layer
        self.ActionCode = mode.ActionCode
        self.ShelfParameter = mode.ShelfParameter
        self.Action = Action(self.subscriber)
        
        self.approach_distance = 0.0 
        self.memorized_theta = 0.0
        self.memorized_y = 0.0
        self.tag_lost_count = 0
        self.rescue_count = 0
        
        self.final_target = 0.20  
        self.creep_turn_1_angle = 0.0
        self.creep_turn_2_angle = 0.0
        self.creep_move_1_dist = 0.0
        self.creep_move_2_dist = 0.0
        
        self.init_PBVS_parame()
        
    def init_PBVS_parame(self):
        self.is_sequence_finished = False
        if self.ActionCode == 10:
            if self.ShelfParameter == 0:
                self.mode = "parking_forkcamera"
            else:
                self.mode = "parking_bodycamera"

        if self.mode == "parking_bodycamera":
            self.subscriber.updown = True
            self.subscriber.marker_2d_pose_x = 0.0
            self.subscriber.marker_2d_pose_y = 0.0
            self.subscriber.offset_x = rospy.get_param(rospy.get_name() + "/bodycamera_tag_offset_x", 0.0)
            
            self.current_parking_sequence = self.ParkingSequence.coarse_search.value 
            self.main_loop()

    def main_loop(self):
        r = rospy.Rate(10)
        while(not rospy.is_shutdown()):
            if(self.PBVS()):
                break
            r.sleep()

    def __del__(self):
        rospy.logwarn('delet PBVS')
        
    def reset_action_states(self):
        self.Action.is_triggered = False
        self.Action.check_wait_time = 0
        self.Action.search_state = 0

    def is_tag_lost(self):
        if self.subscriber.marker_2d_pose_x == 0.0 and self.subscriber.marker_2d_pose_y == 0.0:
            self.tag_lost_count += 1
        else:
            self.tag_lost_count = 0
        return self.tag_lost_count > 5

    def PBVS(self):
        if self._as.is_preempt_requested():
            rospy.logwarn('PBVS Preempted')
            self.current_parking_sequence = self.ParkingSequence.stop.value
            
        self._feedback.feedback = str(self.ParkingSequence(self.current_parking_sequence))
        self._as.publish_feedback(self._feedback)

        if self.mode == "parking_bodycamera":
            
            # ============ 第一階段：遠距粗對齊 ============
            if self.current_parking_sequence == self.ParkingSequence.coarse_search.value:
                self.is_sequence_finished = self.Action.fnSeqSearchTag(40, 60)
                if self.is_sequence_finished:
                    rospy.logwarn("--- Coarse Search OK ---")
                    self.reset_action_states()
                    self.tag_lost_count = 0
                    self.current_parking_sequence = self.ParkingSequence.coarse_center_1.value

            elif self.current_parking_sequence == self.ParkingSequence.coarse_center_1.value:
                self.is_sequence_finished = self.Action.fnSeqCenterAlignment(0.06)
                if self.is_tag_lost():
                    rospy.logwarn("Tag lost during coarse center! Falling back to search...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.coarse_search.value
                elif self.is_sequence_finished:
                    rospy.logwarn("--- Coarse Center 1 OK ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.coarse_theta.value

            elif self.current_parking_sequence == self.ParkingSequence.coarse_theta.value:
                self.is_sequence_finished = self.Action.fnSeqChangingtheta(0.08)
                if self.is_tag_lost():
                    rospy.logwarn("Tag lost during coarse theta! Falling back to search...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.coarse_search.value
                elif self.is_sequence_finished:
                    rospy.logwarn("--- Coarse Theta OK ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.coarse_center_2.value

            elif self.current_parking_sequence == self.ParkingSequence.coarse_center_2.value:
                self.is_sequence_finished = self.Action.fnSeqCenterAlignment(0.04)
                if self.is_tag_lost():
                    rospy.logwarn("Tag lost during coarse center 2! Falling back to search...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.coarse_search.value
                elif self.is_sequence_finished:
                    rospy.logwarn("--- Coarse Center 2 OK ---")
                    current_dist = abs(self.Action.marker_2d_pose_x)
                    self.approach_distance = current_dist - 0.25
                    if self.approach_distance < 0.0: self.approach_distance = 0.0
                    rospy.logwarn("Approaching Safe Target: %.2f m" % self.approach_distance)
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.approach_turn_right.value

            # ============ 第二階段：盲走逼近至 0.25m ============
            elif self.current_parking_sequence == self.ParkingSequence.approach_turn_right.value:
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(-90)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.approach_forward.value

            elif self.current_parking_sequence == self.ParkingSequence.approach_forward.value:
                self.is_sequence_finished = self.Action.fnSeqBlindStraight(self.approach_distance)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.approach_turn_left.value

            elif self.current_parking_sequence == self.ParkingSequence.approach_turn_left.value:
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(90)
                if self.is_sequence_finished:
                    self.subscriber.marker_2d_pose_x = 0.0
                    self.subscriber.marker_2d_pose_y = 0.0
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_search.value

            # ============ 第三階段：細對齊 ============
            elif self.current_parking_sequence == self.ParkingSequence.fine_search.value:
                self.is_sequence_finished = self.Action.fnSeqSearchTag(30, 30)
                if self.is_sequence_finished:
                    rospy.logwarn("--- Fine Search OK ---")
                    self.reset_action_states()
                    self.tag_lost_count = 0 
                    self.current_parking_sequence = self.ParkingSequence.fine_memorize.value

            elif self.current_parking_sequence == self.ParkingSequence.fine_memorize.value:
                self.memorized_theta = -self.Action.marker_2d_theta
                self.memorized_y = self.Action.marker_2d_pose_y
                rospy.logwarn("MEMORIZED! Target Turn: %.2f deg, Target Move: %.2f m" % 
                              (math.degrees(self.memorized_theta), self.memorized_y))
                self.reset_action_states()
                self.current_parking_sequence = self.ParkingSequence.fine_blind_theta.value

            elif self.current_parking_sequence == self.ParkingSequence.fine_blind_theta.value:
                target_deg = math.degrees(self.memorized_theta)
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(target_deg)
                if self.is_sequence_finished:
                    rospy.logwarn("--- Fine Blind Theta OK (Absolutely Parallel!) ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_visual_theta.value

            elif self.current_parking_sequence == self.ParkingSequence.fine_visual_theta.value:
                self.is_sequence_finished = self.Action.fnSeqFineChangingtheta(0.03) 
                if self.is_tag_lost():
                    rospy.logwarn("Tag lost during visual theta! Angle is good enough, moving to center...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_mem_center.value
                elif self.is_sequence_finished:
                    rospy.logwarn("--- Final Visual Theta OK ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_mem_center.value

            elif self.current_parking_sequence == self.ParkingSequence.fine_mem_center.value:
                self.is_sequence_finished = self.Action.fnSeqMemorizedCenterAlignment(0.015, self.memorized_y)
                if self.is_sequence_finished:
                    rospy.logwarn("--- Fine Mem Center OK ---")
                    self.reset_action_states()
                    self.tag_lost_count = 0
                    self.current_parking_sequence = self.ParkingSequence.fine_visual_center.value

            elif self.current_parking_sequence == self.ParkingSequence.fine_visual_center.value:
                self.is_sequence_finished = self.Action.fnSeqCenterAlignment(0.01) 
                if self.is_tag_lost():
                    rospy.logwarn("Tag lost during visual center! Sliding back to find it...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_mem_center.value
                elif self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_reverify_theta.value

            elif self.current_parking_sequence == self.ParkingSequence.fine_reverify_theta.value:
                self.is_sequence_finished = self.Action.fnSeqFineChangingtheta(0.02)
                if self.is_tag_lost():
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.fine_mem_center.value
                elif self.is_sequence_finished:
                    rospy.logwarn("--- Aligned and Perfectly Parallel! Starting Z-Creep... ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_evaluate.value

            # ============ 第四階段：Z字型螃蟹平移逼近 ============
            elif self.current_parking_sequence == self.ParkingSequence.creep_evaluate.value:
                current_depth = abs(self.Action.marker_2d_pose_x)
                
                if current_depth == 0.0:
                    if self.is_tag_lost():
                        rospy.logwarn("Tag totally lost! Executing Rescue Backward to recover FOV...")
                        self.reset_action_states()
                        self.current_parking_sequence = self.ParkingSequence.creep_rescue_backward.value
                    else:
                        rospy.logwarn_throttle(1.0, "Waiting for tag to evaluate distance...")
                    return False
                    
                self.rescue_count = 0
                    
                if abs(current_depth - self.final_target) <= 0.015:
                    rospy.logwarn("--- PERFECT PARKING AT 0.20m REACHED! ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.retreat_turn_left.value
                else:
                    dist_error = current_depth - self.final_target
                    
                    if dist_error > 0:
                        # 【痛改前非】：太遠，右轉10度 前進0.10m 左轉10度 後退0.10m
                        self.creep_turn_1_angle = -10.0
                        self.creep_move_1_dist = 0.10
                        self.creep_turn_2_angle = 10.0
                        self.creep_move_2_dist = -0.10
                        rospy.logwarn("Too far (%.3fm). Creep Closer: R10 -> F0.10 -> L10 -> B0.10", current_depth)
                    else:
                        # 【痛改前非】：太近，左轉10度 前進0.10m 右轉10度 後退0.10m
                        self.creep_turn_1_angle = 10.0
                        self.creep_move_1_dist = 0.10
                        self.creep_turn_2_angle = -10.0
                        self.creep_move_2_dist = -0.10
                        rospy.logwarn("Too close (%.3fm). Creep Away: L10 -> F0.10 -> R10 -> B0.10", current_depth)
                        
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_turn_1.value

            elif self.current_parking_sequence == self.ParkingSequence.creep_turn_1.value:
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(self.creep_turn_1_angle)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_move_1.value

            elif self.current_parking_sequence == self.ParkingSequence.creep_move_1.value:
                self.is_sequence_finished = self.Action.fnSeqBlindStraight(self.creep_move_1_dist)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_turn_2.value

            elif self.current_parking_sequence == self.ParkingSequence.creep_turn_2.value:
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(self.creep_turn_2_angle)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_move_2.value

            elif self.current_parking_sequence == self.ParkingSequence.creep_move_2.value:
                self.is_sequence_finished = self.Action.fnSeqBlindStraight(self.creep_move_2_dist)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_visual_theta.value

            elif self.current_parking_sequence == self.ParkingSequence.creep_visual_theta.value:
                self.is_sequence_finished = self.Action.fnSeqFineChangingtheta(0.02)
                
                if self.is_tag_lost():
                    rospy.logwarn("Tag out of FOV! Using rescue backward...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_rescue_backward.value
                elif self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_visual_center.value

            elif self.current_parking_sequence == self.ParkingSequence.creep_visual_center.value:
                self.is_sequence_finished = self.Action.fnSeqCenterAlignment(0.015)
                
                if self.is_tag_lost():
                    rospy.logwarn("Tag out of FOV during centering! Using rescue backward...")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_rescue_backward.value
                elif self.is_sequence_finished:
                    rospy.logwarn("--- Creep Cycle Centered & Parallel! Re-evaluating Distance ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.creep_evaluate.value

            # ============ 特殊階段：退後救援機制 (FOV Recovery) ============
            elif self.current_parking_sequence == self.ParkingSequence.creep_rescue_backward.value:
                self.is_sequence_finished = self.Action.fnSeqBlindStraight(-0.05)
                
                if abs(self.subscriber.marker_2d_pose_x) > 0.0:
                    rospy.logwarn("Tag FOV Recovered! Snapping to Visual Center...")
                    self.reset_action_states()
                    self.rescue_count = 0 
                    self.current_parking_sequence = self.ParkingSequence.creep_visual_theta.value
                    
                elif self.is_sequence_finished:
                    self.rescue_count += 1
                    if self.rescue_count > 4: 
                        rospy.logwarn("Rescue max distance reached! Absolute fallback to Fine Search.")
                        self.reset_action_states()
                        self.rescue_count = 0
                        self.current_parking_sequence = self.ParkingSequence.fine_search.value
                    else:
                        rospy.logwarn("Still no tag. Rescuing backward again... (Attempt %d/4)", self.rescue_count)
                        self.reset_action_states()

            # ============ 第五階段：自動退回走道 ============
            elif self.current_parking_sequence == self.ParkingSequence.retreat_turn_left.value:
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(90)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.retreat_forward.value

            elif self.current_parking_sequence == self.ParkingSequence.retreat_forward.value:
                self.is_sequence_finished = self.Action.fnSeqBlindStraight(self.approach_distance)
                if self.is_sequence_finished:
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.retreat_turn_right.value

            elif self.current_parking_sequence == self.ParkingSequence.retreat_turn_right.value:
                self.is_sequence_finished = self.Action.fnSeqBlindTurn(-90)
                if self.is_sequence_finished:
                    rospy.logwarn("--- Safely Back to Aisle! ---")
                    self.reset_action_states()
                    self.current_parking_sequence = self.ParkingSequence.stop.value

            # ============ 結束 ============
            elif self.current_parking_sequence == self.ParkingSequence.stop.value:
                rospy.sleep(1)
                return True

        return False