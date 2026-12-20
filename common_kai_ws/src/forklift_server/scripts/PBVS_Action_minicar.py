# -*- coding: utf-8 -*-
import rospy
import numpy as np
import math
from geometry_msgs.msg import Twist
from enum import Enum
from forklift_msg.msg import meteorcar
import statistics

class Action():
    def __init__(self, Subscriber):
        self.cmd_vel = cmd_vel()
        self.Subscriber = Subscriber
        self.pub_fork = rospy.Publisher('/cmd_fork', meteorcar, queue_size = 1)
        self.fork_msg = meteorcar()
        
        self.is_odom_received = False
        self.robot_2d_pose_x = 0.0
        self.robot_2d_pose_y = 0.0
        self.robot_2d_theta = 0.0
        self.initial_robot_pose_x = 0.0
        self.initial_robot_pose_y = 0.0
        self.initial_robot_pose_theta = 0.0
        
        self.is_marker_pose_received = False
        self.marker_2d_pose_x = 0.0
        self.marker_2d_pose_y = 0.0
        self.marker_2d_theta = 0.0
        
        self.check_wait_time = 0
        self.is_triggered = False
        self.search_state = 0

    def SpinOnce(self):
        (self.robot_2d_pose_x, self.robot_2d_pose_y, self.robot_2d_theta, \
         self.marker_2d_pose_x, self.marker_2d_pose_y, self.marker_2d_theta)=self.Subscriber.SpinOnce()
    
    def fnCalcDistPoints(self, x1, x2, y1, y2):
        return math.sqrt((x1 - x2) ** 2. + (y1 - y2) ** 2.)

    def normalize_angle(self, angle):
        while angle > math.pi: angle -= 2.0 * math.pi
        while angle < -math.pi: angle += 2.0 * math.pi
        return angle

    # ==========================================
    # 搖頭尋找 AprilTag
    # ==========================================
    def fnSeqSearchTag(self, left_deg, right_deg):
        self.SpinOnce()
        
        if self.marker_2d_pose_x != 0.0 or self.marker_2d_pose_y != 0.0:
            self.cmd_vel.fnStop()
            return True
            
        if self.is_triggered == False:
            self.is_triggered = True
            self.initial_robot_pose_theta = self.robot_2d_theta
            self.search_state = 1
            
        current_turned = self.normalize_angle(self.robot_2d_theta - self.initial_robot_pose_theta)
        
        twist = Twist()
        if self.search_state == 1:
            twist.angular.z = 0.35 
            if current_turned > math.radians(left_deg):
                self.search_state = 2
                
        elif self.search_state == 2:
            twist.angular.z = -0.35
            if current_turned < -math.radians(right_deg):
                self.search_state = 3
                
        elif self.search_state == 3:
            self.cmd_vel.fnStop()
            rospy.logwarn_throttle(1, "WARNING: Tag not found after full sweep! Restarting search...")
            
            # 【關鍵修復】：讓狀態機自我重置，重新執行下一輪的搖頭搜尋！
            self.search_state = 0
            self.is_triggered = False
            return False

        self.cmd_vel.pub_cmd_vel.publish(twist)
        return False

    # ==========================================
    # 原地自轉平行 Tag (粗調)
    # ==========================================
    def fnSeqChangingtheta(self, threshod):
        self.SpinOnce()
        if self.marker_2d_pose_x == 0.0 and self.marker_2d_pose_y == 0.0:
            self.cmd_vel.fnStop()
            return False

        desired_angle_turn = -self.marker_2d_theta
        self.cmd_vel.fnTurn(desired_angle_turn)
        
        if abs(desired_angle_turn) < threshod:
            self.cmd_vel.fnStop()
            if self.check_wait_time > 10: 
                return True
            else:
                self.check_wait_time += 1
                return False
        else:
            self.check_wait_time = 0
            return False

    # ==========================================
    # 原地自轉平行 Tag (近距極輕柔版) <-- 這是剛剛漏掉的！
    # ==========================================
    def fnSeqFineChangingtheta(self, threshod):
        self.SpinOnce()
        if self.marker_2d_pose_x == 0.0 and self.marker_2d_pose_y == 0.0:
            self.cmd_vel.fnStop()
            # 【新增提示】：如果沒看到 Tag 停下來，至少要喊一聲！
            rospy.logwarn_throttle(1.0, "Visual Theta: Tag lost or flickering, waiting...")
            return False

        desired_angle_turn = -self.marker_2d_theta
        self.cmd_vel.fnFineTurn(desired_angle_turn)
        
        if abs(desired_angle_turn) < threshod:
            self.cmd_vel.fnStop()
            if self.check_wait_time > 10: 
                return True
            else:
                self.check_wait_time += 1
                return False
        else:
            self.check_wait_time = 0
            return False

    # ==========================================
    # 前後直走置中 Tag
    # ==========================================
    def fnSeqCenterAlignment(self, offset_threshold):
        self.SpinOnce()
        if self.marker_2d_pose_x == 0.0 and self.marker_2d_pose_y == 0.0:
            self.cmd_vel.fnStop()
            return False

        error = self.marker_2d_pose_y 
        
        if abs(error) < offset_threshold:
            self.cmd_vel.fnStop()
            if self.check_wait_time > 10:
                return True
            else:
                self.check_wait_time += 1
                return False
        else:
            self.cmd_vel.fnAlignForwardBack(error)
            self.check_wait_time = 0
            return False

    # ==========================================
    # 記憶型混合置中 (盲摸 + 視覺)
    # ==========================================
    def fnSeqMemorizedCenterAlignment(self, offset_threshold, mem_y):
        self.SpinOnce()
        
        if self.marker_2d_pose_x != 0.0 or self.marker_2d_pose_y != 0.0:
            error = self.marker_2d_pose_y 
            if abs(error) < offset_threshold:
                self.cmd_vel.fnStop()
                if self.check_wait_time > 10:
                    return True
                else:
                    self.check_wait_time += 1
                    return False
            else:
                self.cmd_vel.fnAlignForwardBack(error)
                self.check_wait_time = 0
                return False
        else:
            self.check_wait_time = 0
            twist = Twist()
            
            # 相機在右邊：Tag 記憶位置偏左 (mem_y < 0) 代表在前方 -> 車子要前進
            if mem_y < 0:
                twist.linear.x = 0.12  
            else:
                twist.linear.x = -0.12 
                
            if twist.linear.x > 0 and twist.linear.x < 0.10: twist.linear.x = 0.10
            elif twist.linear.x < 0 and twist.linear.x > -0.10: twist.linear.x = -0.10
            
            self.cmd_vel.pub_cmd_vel.publish(twist)
            rospy.logwarn_throttle(1.0, "Tag not in view! Moving blindly to find it...")
            return False

    # ==========================================
    # 盲轉 (Odom Dead Reckoning)
    # ==========================================
    def fnSeqBlindTurn(self, target_deg):
        self.SpinOnce()
        if not self.is_triggered:
            self.is_triggered = True
            self.initial_robot_pose_theta = self.robot_2d_theta
            
        current_turned = self.normalize_angle(self.robot_2d_theta - self.initial_robot_pose_theta)
        target_rad = math.radians(target_deg)
        error = self.normalize_angle(target_rad - current_turned)
        
        if abs(error) < 0.05: 
            self.cmd_vel.fnStop()
            if self.check_wait_time > 5:
                return True
            else:
                self.check_wait_time += 1
                return False
        else:
            self.check_wait_time = 0
            twist = Twist()
            twist.angular.z = 1.2 * error
            if twist.angular.z > 0 and twist.angular.z < 0.32: twist.angular.z = 0.32
            elif twist.angular.z < 0 and twist.angular.z > -0.32: twist.angular.z = -0.32
            
            if twist.angular.z > 0.5: twist.angular.z = 0.5
            elif twist.angular.z < -0.5: twist.angular.z = -0.5
            
            self.cmd_vel.pub_cmd_vel.publish(twist)
            return False

    # ==========================================
    # 盲走直行 (支援前進與後退)
    # ==========================================
    def fnSeqBlindStraight(self, target_dist):
        self.SpinOnce()
        if not self.is_triggered:
            self.is_triggered = True
            self.initial_robot_pose_x = self.robot_2d_pose_x
            self.initial_robot_pose_y = self.robot_2d_pose_y
            
        dist = self.fnCalcDistPoints(self.initial_robot_pose_x, self.robot_2d_pose_x, self.initial_robot_pose_y, self.robot_2d_pose_y)
        
        # 【核心修正】：取絕對值來比較距離
        abs_target_dist = abs(target_dist)
        
        if dist > abs_target_dist - 0.015:
            self.cmd_vel.fnStop()
            if self.check_wait_time > 5:
                return True
            else:
                self.check_wait_time += 1
                return False
        else:
            self.check_wait_time = 0
            twist = Twist()
            # 【核心修正】：根據正負號決定前進還是倒車
            if target_dist >= 0:
                twist.linear.x = 0.12  # 前進
            else:
                twist.linear.x = -0.12 # 後退
                
            self.cmd_vel.pub_cmd_vel.publish(twist)
            return False

# =======================================================
# 底層馬達速度發布器
# =======================================================
class cmd_vel():
    def __init__(self):
        self.pub_cmd_vel = rospy.Publisher('/cmd_vel', Twist, queue_size = 1)
        self.front = True

    def cmd_pub(self, twist):
        if not self.front:
            twist.linear.x = -twist.linear.x

        if twist.angular.z > 0.5: twist.angular.z = 0.5
        elif twist.angular.z < -0.5: twist.angular.z = -0.5
        
        if twist.linear.x > 0 and twist.linear.x < 0.02: twist.linear.x = 0.10
        elif twist.linear.x < 0 and twist.linear.x > -0.02: twist.linear.x = -0.10   
        
        if twist.linear.x > 0.2: twist.linear.x = 0.2
        elif twist.linear.x < -0.2: twist.linear.x = -0.2                     
        
        if twist.angular.z > 0 and twist.angular.z < 0.32: twist.angular.z = 0.32
        elif twist.angular.z < 0 and twist.angular.z > -0.32: twist.angular.z = -0.32
        
        self.pub_cmd_vel.publish(twist)

    def fnStop(self):
        twist = Twist()
        self.cmd_pub(twist)

    def fnTurn(self, theta):
        Kp = 2.0  # 👈 【修改 1】：比例放大係數從 1.5 拉高到 2.0，看到誤差就給更大的力
        angular_z = Kp * theta
        twist = Twist()
        twist.angular.z = -angular_z
        
        # 👈 【修改 2】：最高限速拉高。原本被底層限制在 0.5，粗調可以給到 0.6 讓它轉快一點
        if twist.angular.z > 0.6: twist.angular.z = 0.6
        elif twist.angular.z < -0.6: twist.angular.z = -0.6
        
        # 👈 【修改 3】：最低啟動底薪拉高！原本是 0.32，現在拉高到 0.40 硬推過去！
        # 如果 0.40 還是轉不太動，你可以大膽把它改成 0.45 甚至 0.50
        if twist.angular.z > 0 and twist.angular.z < 0.40: twist.angular.z = 0.40
        elif twist.angular.z < 0 and twist.angular.z > -0.40: twist.angular.z = -0.40
        
        # 直接發布，不經過 self.cmd_pub，避免被舊的共用限速器降速
        self.pub_cmd_vel.publish(twist)

    # 【這也是漏掉的，近距輕柔微調馬達輸出】
    def fnFineTurn(self, theta):
        Kp = 3.0  
        angular_z = Kp * theta
        twist = Twist()
        twist.angular.z = -angular_z
        
        # 為了防止微調時甩過頭，最高限速壓低一點
        if twist.angular.z > 0.35: twist.angular.z = 0.35
        elif twist.angular.z < -0.35: twist.angular.z = -0.35
        
        # 依然要給底薪克服摩擦力
        if twist.angular.z > 0 and twist.angular.z < 0.30: twist.angular.z = 0.30
        elif twist.angular.z < 0 and twist.angular.z > -0.30: twist.angular.z = -0.30
        
        self.pub_cmd_vel.publish(twist)

    def fnAlignForwardBack(self, error):
        Kp_linear = 0.5 
        twist = Twist()
        
        twist.linear.x = -Kp_linear * error

        if twist.linear.x > 0 and twist.linear.x < 0.10: twist.linear.x = 0.10
        elif twist.linear.x < 0 and twist.linear.x > -0.10: twist.linear.x = -0.10
        if twist.linear.x > 0.10: twist.linear.x = 0.10
        elif twist.linear.x < -0.10: twist.linear.x = -0.10
        self.cmd_pub(twist)

    def fnGoStraight(self,v):
        twist = Twist()
        twist.linear.x = v*0.8
        self.cmd_pub(twist)