#! /usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
from geometry_msgs.msg import Twist
import sys, select, termios, tty
import tf2_ros
import os
import threading
import math
import time
import shutil
from datetime import datetime

# ================= 設定區 =================
OUTPUT_FILE = "recorded_waypoints.txt"
LINEAR_SPEED = 0.5   
ANGULAR_SPEED = 0.3  
# CMD_TOPIC = '/cmd_vel_robot'
CMD_TOPIC = '/cmd_vel'  
DRIFT_DIST_THRESHOLD = 5.0   
CHECK_INTERVAL = 1.0         
# =========================================

# 顏色代碼
YELLOW = '\033[93m'
RED = '\033[91m'
GREEN = '\033[92m'
RESET = '\033[0m'

msg = """
=======================================================
   全合一鍵盤控制 + 自動圖資生成器 (安全備份版)
=======================================================
【移動控制】
   u    i    o
   j    k    l
   m    ,    .

   k : 停車 (Stop)

【錄製功能】
   p : 記錄下一個 P 點 (P1, P2...) -> 權重 4
   r : 記錄自轉點 (P-R) -> 強制鎖定座標, 權重 1
   
   CTRL-C : 生成完整 Launch 參數並離開
            (會自動備份舊檔案，不用怕覆蓋)
=======================================================
"""

moveBindings = {
    'i':(1,0,0,0),
    'o':(1,0,0,-1),
    'j':(0,0,0,1),
    'l':(0,0,0,-1),
    'u':(1,0,0,1),
    ',':(-1,0,0,0),
    '.':(-1,0,0,1),
    'm':(-1,0,0,-1),
}

class TeleopRecorder():
    def __init__(self):
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.waypoints_data = {}
        self.p_counter = 1
        self.last_p_index = 0
        
        # --- 漂移監控 ---
        self.stop_monitor = False
        self.last_monitor_pose = None
        self.monitor_thread = threading.Thread(target=self.drift_monitor)
        self.monitor_thread.daemon = True 
        self.monitor_thread.start()

    def get_key(self):
        tty.setraw(sys.stdin.fileno())
        rlist, _, _ = select.select([sys.stdin], [], [], 0.1) 
        if rlist:
            key = sys.stdin.read(1)
        else:
            key = ''
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)
        return key

    def get_pose(self, silent=False):
        try:
            trans = self.tf_buffer.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(0.1))
            x = round(trans.transform.translation.x, 3)
            y = round(trans.transform.translation.y, 3)
            z = round(trans.transform.rotation.z, 3)
            w = round(trans.transform.rotation.w, 3)
            return [x, y, z, w]
        except Exception as e:
            if not silent:
                print(f"\r\n[Error] 無法獲取 TF: {e}")
            return None

    def drift_monitor(self):
        while not rospy.is_shutdown() and not self.stop_monitor:
            current_pose = self.get_pose(silent=True)
            if current_pose is not None and self.last_monitor_pose is not None:
                dx = current_pose[0] - self.last_monitor_pose[0]
                dy = current_pose[1] - self.last_monitor_pose[1]
                dist = math.sqrt(dx**2 + dy**2)
                if dist > DRIFT_DIST_THRESHOLD:
                    print(f"\n{YELLOW}========================================{RESET}")
                    print(f"{YELLOW}[警告] 偵測到定位劇烈漂移！瞬間移動 {dist:.2f} m{RESET}")
                    print(f"{YELLOW}========================================{RESET}")
                    print('\a') 
            if current_pose is not None:
                self.last_monitor_pose = current_pose
            time.sleep(CHECK_INTERVAL)

    def record_p_point(self):
        name = f"P{self.p_counter}"
        pose = self.get_pose()
        if pose:
            self.waypoints_data[name] = pose
            print(f"\r\n[錄製] {name} 已儲存: {pose}")
            self.last_p_index = self.p_counter
            self.p_counter += 1
        else:
            print("\r\n[失敗] 無法錄製 P 點")

    def record_r_point(self):
        if self.last_p_index == 0:
            print("\r\n[警告] 請先錄製 P 點")
            return
        
        prev_p_name = f"P{self.last_p_index}"
        if prev_p_name not in self.waypoints_data:
            print(f"\r\n[錯誤] 找不到 {prev_p_name}")
            return

        name = f"P{self.last_p_index}R"
        current_pose = self.get_pose()
        if current_pose:
            prev_p_pose = self.waypoints_data[prev_p_name]
            forced_pose = [prev_p_pose[0], prev_p_pose[1], current_pose[2], current_pose[3]]
            self.waypoints_data[name] = forced_pose
            print(f"\r\n[錄製] {name} (自轉) 已儲存，座標鎖定為 {prev_p_name}")
        else:
            print("\r\n[失敗] 無法錄製 R 點")

    def save_file(self):
        # --- 自動備份機制 ---
        if os.path.exists(OUTPUT_FILE):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            backup_name = f"{OUTPUT_FILE}_{timestamp}.bak"
            shutil.copy(OUTPUT_FILE, backup_name)
            print(f"\r\n{GREEN}[備份] 發現舊檔案，已自動備份為: {backup_name}{RESET}")
        # ------------------

        print(f"\r\n正在生成 Launch 參數與圖資到 {OUTPUT_FILE} ...")
        
        def sort_key(key):
            num = int(''.join(filter(str.isdigit, key)))
            is_r = 0.5 if 'R' in key else 0
            return num + is_r

        sorted_keys = sorted(self.waypoints_data.keys(), key=sort_key)

        with open(OUTPUT_FILE, "w") as f:
            # Graph
            f.write('    <rosparam param="graph">\n')
            f.write('    {\n')
            for i in range(len(sorted_keys) - 1):
                curr_node = sorted_keys[i]
                next_node = sorted_keys[i+1]
                weight = 1 if (next_node == curr_node + 'R') else 4
                f.write(f'        "{curr_node}": {{"{next_node}": {weight}}},\n')
            
            if sorted_keys:
                last_node = sorted_keys[-1]
                f.write(f'        "{last_node}": {{"{last_node}": 1}},\n')
            f.write('    }\n')
            f.write('    </rosparam>\n\n')

            # Waypoints
            f.write('    <rosparam param="waypoints">\n')
            f.write('    {\n')
            for key in sorted_keys:
                v = self.waypoints_data[key]
                f.write(f'        "{key}": [{v[0]}, {v[1]}, {v[2]}, {v[3]}],\n')
            f.write('    }\n')
            f.write('    </rosparam>\n')
        
        print(f"{GREEN}✅ 檔案已生成！{RESET}")

    def stop(self):
        self.stop_monitor = True

if __name__=="__main__":
    settings = termios.tcgetattr(sys.stdin)
    rospy.init_node('teleop_recorder')
    
    recorder = TeleopRecorder()
    pub = rospy.Publisher(CMD_TOPIC, Twist, queue_size=1)
    
    x = 0; y = 0; z = 0; th = 0

    print(msg)
    rospy.sleep(1.0)
    print("準備就緒！開始駕駛...\n")

    try:
        while not rospy.is_shutdown():
            key = recorder.get_key()
            
            if key == 'p':
                recorder.record_p_point()
                continue
            elif key == 'r':
                recorder.record_r_point()
                continue
            
            if key in moveBindings.keys():
                x = moveBindings[key][0]
                y = moveBindings[key][1]
                z = moveBindings[key][2]
                th = moveBindings[key][3]
            elif key == 'k':
                x = 0; y = 0; z = 0; th = 0
            elif (key == '\x03'): 
                break
            elif key == '': 
                pass
            else:
                x = 0; y = 0; z = 0; th = 0

            twist = Twist()
            twist.linear.x = x * LINEAR_SPEED
            twist.linear.y = y * LINEAR_SPEED
            twist.linear.z = z * LINEAR_SPEED
            twist.angular.x = 0; twist.angular.y = 0
            twist.angular.z = th * ANGULAR_SPEED
            pub.publish(twist)

    except Exception as e:
        print(e)

    finally:
        recorder.stop()
        twist = Twist()
        pub.publish(twist)
        recorder.save_file()
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, settings)