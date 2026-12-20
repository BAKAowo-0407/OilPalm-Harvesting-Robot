#! /usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
import forklift_server.msg
from geometry_msgs.msg import PoseStamped, Point, Quaternion
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Pose
from visualization_msgs.msg import Marker
import tf2_ros
import heapq
import math
import numpy as np 
import dynamic_reconfigure.client

# ==============================================================================
# GraphGenerator 類別 - 自動生成圖資與 S 點
# ==============================================================================
class GraphGenerator():
    def __init__(self, raw_waypoints, insert_step=4.0):
        self.raw_waypoints = raw_waypoints
        self.insert_step = insert_step
        self.generated_waypoints = raw_waypoints.copy()
        self.generated_graph = {}
        self.s_node_counter = 1

    def generate(self):
        rospy.loginfo(f"開始自動生成圖資 (每 {self.insert_step}m 插入 S 點)...")
        
        # 1. 找出所有的 P 點並排序
        p_keys = [k for k in self.raw_waypoints.keys() if k.startswith('P') and 'R' not in k]
        p_keys.sort(key=lambda x: int(x[1:])) # 依照數字排序 P1, P2...
        
        if not p_keys:
            rospy.logerr("找不到任何 P 點！無法生成圖資。")
            return {}, {}

        # 2. 依序連接 P 點
        for i in range(len(p_keys) - 1):
            current_p = p_keys[i]      
            next_p = p_keys[i+1]       
            current_r = current_p + 'R' 
            
            # 決定起點：如果有 R 點，移動的起點就是 R 點
            start_node = current_r if current_r in self.raw_waypoints else current_p
            end_node = next_p

            # [連線 1] 原地自轉: P -> PR (權重 1)
            if current_r in self.raw_waypoints:
                self.add_edge(current_p, current_r, 1)

            # [連線 2] 移動: Start -> End (中間插 S 點)
            self.create_interpolated_path(start_node, end_node)

        # 處理最後一個點的自轉
        last_p = p_keys[-1]
        last_r = last_p + 'R'
        if last_r in self.raw_waypoints:
            self.add_edge(last_p, last_r, 1)

        rospy.loginfo(f"圖資生成完畢！共生成 {self.s_node_counter-1} 個 S 點。")
        return self.generated_graph, self.generated_waypoints

    def add_edge(self, u, v, weight):
        # 處理起點 u
        if u not in self.generated_graph: self.generated_graph[u] = {}
        self.generated_graph[u][v] = weight
        
        # 【新增這行】確保終點 v 也在 graph 的 key 裡面 (避免報錯)
        if v not in self.generated_graph: self.generated_graph[v] = {}

    def create_interpolated_path(self, start_name, end_name):
        start_pose = np.array(self.generated_waypoints[start_name])
        end_pose = np.array(self.generated_waypoints[end_name])
        
        dist = np.linalg.norm(start_pose[:2] - end_pose[:2])
        
        if dist <= self.insert_step:
            self.add_edge(start_name, end_name, 4)
        else:
            num_segments = int(np.ceil(dist / self.insert_step))
            step_vector = (end_pose - start_pose) / num_segments
            prev_node = start_name
            
            for i in range(1, num_segments):
                s_name = f"S{self.s_node_counter}"
                self.s_node_counter += 1
                
                # 計算新座標
                new_pose = start_pose + step_vector * i
                
                # 【重要修正】: 四元數標準化 (Normalize Quaternion)
                # 假設格式為 [x, y, z_quat, w_quat]，我們只標準化後兩位
                quat = new_pose[2:]
                norm = np.linalg.norm(quat)
                if norm > 0:
                    new_pose[2:] = quat / norm
                
                self.generated_waypoints[s_name] = new_pose.tolist()
                self.add_edge(prev_node, s_name, 4)
                prev_node = s_name
            
            self.add_edge(prev_node, end_name, 4)

# ==============================================================================
# TopologyMap 類別
# ==============================================================================
class TopologyMap():
    def __init__(self, start_node):
        self.start_node  = start_node
    def path(self, goal, graph):
        if goal not in graph:
            rospy.logerr(f"目標點 {goal} 不在生成的圖資中！")
            return []
        print("Path from {} to {}:".format(self.start_node, goal))
        parent_map, _ = self.dijkstra(graph, self.start_node)
        path = self.reconstruct_path(parent_map, goal)
        self.start_node = goal
        return path
    def init_distance(self, graph, s):
        distance = {s: 0}
        for vertex in graph:
            if vertex != s: distance[vertex] = math.inf
        return distance
    def dijkstra(self, graph, s):
        pqueue = []
        heapq.heappush(pqueue, (0, s))
        seen = set()
        parent = {s: None}
        distance = self.init_distance(graph, s)
        while pqueue:
            dist, vertex = heapq.heappop(pqueue)
            seen.add(vertex)
            if vertex not in graph: continue
            nodes = graph[vertex].keys()
            for w in nodes:
                if w not in seen:
                    if dist + graph[vertex][w] < distance[w]:
                        heapq.heappush(pqueue, (dist + graph[vertex][w], w))
                        parent[w] = vertex
                        distance[w] = dist + graph[vertex][w]
        return parent, distance
    def reconstruct_path(self, parent, end):
        path = [end]
        curr = end
        while parent.get(curr) is not None:
            path.append(parent[curr])
            curr = parent[curr]
        path.reverse()
        return path

# ==============================================================================
# TopologyMapAction 類別
# ==============================================================================
class TopologyMapAction():
    _result = forklift_server.msg.TopologyMapResult()
    _feedback = forklift_server.msg.TopologyMapFeedback()

    def __init__(self, name):
        self._action_name = name        
        self.init_param() # 自動生成圖資
        self.TopologyMap = TopologyMap(self.start_node)
        self.robot_pose = None 




        # === 新增：建立 TEB 動態參數客戶端與狀態旗標 ===
        self.teb_client = dynamic_reconfigure.client.Client("/move_base/TebLocalPlannerROS")
        self.current_is_fast_mode = None 
        # ===============================================




        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # LIO-SAM 的里程計訂閱
        rospy.Subscriber('/lio_sam/mapping/odometry', Odometry, self.odom_callback, queue_size=1)

        # hdl 的里程計訂閱
        # rospy.Subscriber('/odom', Odometry, self.odom_callback, queue_size=1)


        rospy.Subscriber('/goal', PoseStamped, self.rviz_goal_callback, queue_size=1)
        
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
        self.move_base_client = actionlib.SimpleActionClient('move_base',MoveBaseAction)
        rospy.loginfo("正在等待 move_base action server...")
        self.move_base_client.wait_for_server()
        rospy.loginfo("已成功連接到 move_base action server！")
        
        self._as = actionlib.SimpleActionServer(self._action_name, forklift_server.msg.TopologyMapAction, execute_cb=self.execute_cb, auto_start = False)
        self._as.start()
        rospy.loginfo("TopologyMap Action Server 已啟動。")

    def init_param(self):
        self.start_node = rospy.get_param(rospy.get_name() + "/start_node", "P1")
        raw_waypoints = rospy.get_param(rospy.get_name() + "/waypoints")
        
        # 使用生成器 (每 4.0 公尺插一個 S 點)
        generator = GraphGenerator(raw_waypoints, insert_step=4.0)
        # 如果不想插 S 點，設定一個非常大的距離閾值
        # generator = GraphGenerator(raw_waypoints, insert_step=9999.0) 

        self.graph, self.waypoints = generator.generate()
        
        # 回寫參數供 Debug
        rospy.set_param(rospy.get_name() + "/graph", self.graph)
        rospy.set_param(rospy.get_name() + "/waypoints", self.waypoints)

        self.switch_distance_threshold = rospy.get_param("~switch_distance_threshold", 1.2) 
        rospy.loginfo(f"快速通過點的切換距離閾值: {self.switch_distance_threshold} 公尺")
        self.trigger = True; self.pre_odom = 0.0; self.odom_pass = 0.0

    def odom_callback(self, msg):
        self.robot_pose = msg.pose.pose
        yaw_r = self.get_yaw_from_quaternion(self.robot_pose.orientation)
        if not self.trigger: 
            self.pre_odom = yaw_r; self.odom_pass = 0.0; self.trigger = True
        
        angle_diff = yaw_r - self.pre_odom
        if angle_diff > math.pi: angle_diff -= 2 * math.pi
        elif angle_diff < -math.pi: angle_diff += 2 * math.pi
        self.odom_pass += angle_diff
        self.pre_odom = yaw_r

    def get_current_pose(self):
        try:
            trans = self.tf_buffer.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(0.1))
            time_diff = (rospy.Time.now() - trans.header.stamp).to_sec()
            
            # 安全檢查：數據延遲 > 0.5 秒視為失效
            if time_diff > 0.5:
                 rospy.logerr_throttle(0.5, f"【危險】定位數據延遲過高: {time_diff:.2f}s")
                 return None
            p = Pose()
            p.position.x = trans.transform.translation.x
            p.position.y = trans.transform.translation.y
            p.position.z = trans.transform.translation.z
            p.orientation = trans.transform.rotation
            return p
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            return None

    def check_safety_stop(self):
        current_map_pose = self.get_current_pose()
        if current_map_pose is None:
            rospy.logerr_throttle(0.5, "!!! 定位丟失 -> 緊急煞車 !!!")
            self.move_base_client.cancel_all_goals()
            self.cmd_pub.publish(Twist()) 
            return False, None
        return True, current_map_pose

    def calculate_distance(self, pose1, pose2):
        return math.sqrt((pose1.position.x - pose2.position.x)**2 + (pose1.position.y - pose2.position.y)**2)

    def create_move_base_goal_from_waypoint(self, waypoint_name):
        pose_array = self.waypoints[waypoint_name]
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose = Pose(Point(pose_array[0], pose_array[1], 0), Quaternion(0, 0, pose_array[2], pose_array[3]))
        return goal

    def rviz_goal_callback(self, msg):
        rospy.loginfo("收到來自 Rviz 的新目標！")
        if self._as.is_active(): self._as.set_preempted()
        goal = MoveBaseGoal()
        goal.target_pose = msg
        self.move_base_client.send_goal_and_wait(goal)

    def get_yaw_from_quaternion(self, quaternion):
        try:
            import tf
            euler = tf.transformations.euler_from_quaternion([quaternion.x, quaternion.y, quaternion.z, quaternion.w])
            return euler[2] 
        except (ImportError, AttributeError):
             return math.atan2(2 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y), 1 - 2 * (quaternion.y**2 + quaternion.z**2))

    def self_spin(self, z2, w2):
        rospy.loginfo("執行手動原地自轉...")
        self.move_base_client.cancel_all_goals(); rospy.sleep(0.2)
        self.trigger = False; self.odom_pass = 0.0; rospy.sleep(0.1)
        
        current_map_pose = None
        for _ in range(10): 
            pose = self.get_current_pose()
            if pose: current_map_pose = pose; break
            rospy.sleep(0.1)
        if current_map_pose is None: rospy.logerr("自轉失敗:定位無效"); return

        # 使用 Map Frame 計算絕對角度差
        yaw_1 = self.get_yaw_from_quaternion(current_map_pose.orientation)
        yaw_2 = self.get_yaw_from_quaternion(Quaternion(0, 0, z2, w2))
        desire_angle = yaw_2 - yaw_1
        if desire_angle > math.pi: desire_angle -= 2 * math.pi
        elif desire_angle < -math.pi: desire_angle += 2 * math.pi
        
        rospy.loginfo(f"自轉: {math.degrees(yaw_1):.1f}°->{math.degrees(yaw_2):.1f}°")

        speed = Twist(); rate = rospy.Rate(100)
        while abs(self.odom_pass) < abs(desire_angle) and not rospy.is_shutdown():
            if self._as.is_active() and self._as.is_preempt_requested(): break
            error = desire_angle - self.odom_pass
            speed.angular.z = max(-0.75, min(0.75, error * 1.5))
            if abs(error) < 0.035: break
            self.cmd_pub.publish(speed); rate.sleep()
        self.cmd_pub.publish(Twist()); self.trigger = True; rospy.loginfo("自轉完成")

    def execute_cb(self, msg):
        rospy.loginfo(f'TopologyMap 收到目標: {msg.goal}')
        if not msg.goal: self._as.set_aborted(); return
        
        while not rospy.is_shutdown():
            is_safe, _ = self.check_safety_stop()
            if is_safe: break
            rospy.loginfo_throttle(2, "等待定位..."); rospy.sleep(0.5)
            if self._as.is_preempt_requested(): return 
        
        path = self.TopologyMap.path(msg.goal, self.graph)
        rospy.loginfo(f"路徑: {' -> '.join(path)}")

        # =========================================================
        # [修改] 1. 導航一開始，先記錄最初的「起步位置」
        is_safe, start_map_pose = self.check_safety_stop()
        segment_start_pose = start_map_pose if is_safe else None
        # =========================================================

        for i, target_waypoint_name in enumerate(path):
            if self._as.is_preempt_requested():
                self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return

            # 檢查原地旋轉 (P -> PR)
            is_inplace_rotation = False
            if i > 0:
                prev_waypoint_name = path[i - 1]
                if (self.waypoints[target_waypoint_name][:2] == self.waypoints[prev_waypoint_name][:2]):
                    is_inplace_rotation = True
            
            if is_inplace_rotation:
                self.self_spin(self.waypoints[target_waypoint_name][2], self.waypoints[target_waypoint_name][3])
                rospy.sleep(2.0)
                
                # =========================================================
                # [修改] 2. 原地自轉完畢後，這裡視為新的起步點，更新位置
                is_safe, start_map_pose = self.check_safety_stop()
                segment_start_pose = start_map_pose if is_safe else None
                # =========================================================
                continue

            # (注意：這裡把原本每次迴圈都會重置起步位置的程式碼刪掉了！)

            # 移動邏輯
            is_fast_pass = target_waypoint_name.startswith('S')
            rospy.loginfo(f"前往: {target_waypoint_name} (快速: {is_fast_pass})")
            goal_to_send = self.create_move_base_goal_from_waypoint(target_waypoint_name)
            self.move_base_client.send_goal(goal_to_send)

            monitor_rate = rospy.Rate(10)

            # 尋找陣列中「下一個 P 點」的座標，用來計算減速時機
            next_p_pose = None
            for future_node in path[i:]:  
                if future_node.startswith('P') and 'R' not in future_node:
                    next_p_array = self.waypoints[future_node]
                    next_p_pose = Pose()
                    next_p_pose.position.x = next_p_array[0]
                    next_p_pose.position.y = next_p_array[1]
                    break

            if is_fast_pass:
                # S 點: 檢查距離並切換
                while not rospy.is_shutdown():
                    if self._as.is_preempt_requested():
                        self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return
                    
                    is_safe, current_map_pose = self.check_safety_stop()
                    if not is_safe: monitor_rate.sleep(); continue

                    if current_map_pose and next_p_pose and segment_start_pose:
                        dist_to_next_p = self.calculate_distance(current_map_pose, next_p_pose)
                        dist_from_start = self.calculate_distance(current_map_pose, segment_start_pose)
                        
                        # 條件：距離下個 P 點 > 3.0m，且離開起點 > 3.0m，才允許進入高速模式
                        if dist_to_next_p > 3.0 and dist_from_start > 3.0:
                            self.update_teb_speed(True)
                        else:
                            self.update_teb_speed(False)
                    
                    dist = self.calculate_distance(current_map_pose, goal_to_send.target_pose.pose)
                    if dist < self.switch_distance_threshold:
                        rospy.loginfo(f"{target_waypoint_name} 接近切換"); break
                    monitor_rate.sleep()
            else: 
                # P 點: 輪詢檢查抵達狀態 + 安全檢查
                finished = False
                while not finished and not rospy.is_shutdown():
                    if self._as.is_preempt_requested():
                        self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return
                    
                    is_safe, current_map_pose = self.check_safety_stop()
                    if not is_safe: continue 

                    if current_map_pose and next_p_pose and segment_start_pose:
                        dist_to_next_p = self.calculate_distance(current_map_pose, next_p_pose)
                        dist_from_start = self.calculate_distance(current_map_pose, segment_start_pose)
                        
                        if dist_to_next_p > 3.0 and dist_from_start > 3.0:
                            self.update_teb_speed(True)
                        else:
                            self.update_teb_speed(False)

                    finished = self.move_base_client.wait_for_result(rospy.Duration(0.05))

                if self.move_base_client.get_state() != actionlib.GoalStatus.SUCCEEDED:
                    self._as.set_aborted(); return
                rospy.loginfo("已抵達 P 點"); rospy.sleep(1.0) 

                # =========================================================
                # [修改] 3. 成功抵達 P 點並停站休息後，將這裡視為下一段路的起步點
                is_safe, start_map_pose = self.check_safety_stop()
                segment_start_pose = start_map_pose if is_safe else None
                # =========================================================
        
        if not self._as.is_preempt_requested():
            self._result.result = 'success'; self._as.set_succeeded(self._result)




    # # === 新增：動態切換速度參數的方法 ===
    # def update_teb_speed(self, fast_mode):
    #     # 檢查是否需要切換，避免以 10Hz 頻率瘋狂發送重複指令
    #     if self.current_is_fast_mode == fast_mode:
    #         return 
            
    #     if fast_mode:
    #         rospy.loginfo("距離下個 P 點甚遠，切換為【高速直線模式】")
    #         self.teb_client.update_configuration({
    #             "max_vel_x": 1.9, #0.5, #1.9,  # 要求的高速
    #             "acc_lim_x": 0.5,
    #             "weight_optimaltime": 30,
    #             "acc_lim_theta": 0.3,
    #             "max_vel_theta": 0.6,

    #             "weight_viapoint" : 10, # 增加對途徑點的重視，減少偏離路徑的情況
    #             "global_plan_viapoint_sep": 2,
    #             "allow_init_with_backwards_motion": True,
    #             "free_goal_vel": True

    #         })
    #     else:
    #         rospy.loginfo("接近 P 點/轉彎處，切換為【低速精準模式】")
    #         self.teb_client.update_configuration({
    #             "max_vel_x": 0.3, #for u #0.5,  # 原本設定的安全低速
    #             "acc_lim_x": 0.2, #0.1
    #             "weight_optimaltime": 5, #1 
    #             "acc_lim_theta": 0.4, #0.3 
    #             "max_vel_theta": 0.8,

    #             "weight_viapoint" : 50, # 增加對途徑點的重視，減少偏離路徑的情況
    #             "global_plan_viapoint_sep": 0.5,
    #             "allow_init_with_backwards_motion": False,
    #             "free_goal_vel": False

    #         })
            
    #     self.current_is_fast_mode = fast_mode
    # # ===============================================


    def update_teb_speed(self, fast_mode):
        # C組實驗：固定高速模式
        #fast_mode = False

        # 檢查是否需要切換，避免以 10Hz 頻率瘋狂發送重複指令
        if self.current_is_fast_mode == fast_mode:
            return 
            
        if fast_mode:
            rospy.loginfo("距離下個 P 點甚遠，切換為【高速直線模式】")
            self.teb_client.update_configuration({
                "max_vel_x": 1.9,
                "acc_lim_x": 0.5,
                "weight_optimaltime": 30,
                "acc_lim_theta": 0.3,
                "max_vel_theta": 0.6,

                "weight_viapoint": 10,
                "global_plan_viapoint_sep": 2,
                "allow_init_with_backwards_motion": True,
                "free_goal_vel": True
            })
        else:
            rospy.loginfo("接近 P 點/轉彎處，切換為【低速精準模式】")
            self.teb_client.update_configuration({
                "max_vel_x": 0.3,
                "acc_lim_x": 0.2,
                "weight_optimaltime": 5,
                "acc_lim_theta": 0.4,
                "max_vel_theta": 0.8,

                "weight_viapoint": 50,
                "global_plan_viapoint_sep": 0.5,
                "allow_init_with_backwards_motion": False,
                "free_goal_vel": False
            })
            
        self.current_is_fast_mode = fast_mode





class MarkerViewer():
    def __init__(self, waypoints_data):
        self.waypoints = waypoints_data
        self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=10)
        self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=10)
        rospy.Timer(rospy.Duration(1.0), self.publish_all_markers, oneshot=True)
    def publish_all_markers(self, event=None):
        for i, name in enumerate(self.waypoints):
            self.publish_marker(name, i); rospy.sleep(0.01)
    def publish_marker(self, GoalName, marker_id):
        marker = Marker(); marker.action = Marker.ADD; marker.header.frame_id = 'map'; marker.header.stamp = rospy.Time.now()
        marker.ns = "waypoints_arrows"; marker.id = marker_id; marker.type = Marker.ARROW; marker.lifetime = rospy.Duration()
        pose_array = self.waypoints[GoalName]
        marker.pose = Pose(Point(pose_array[0], pose_array[1], 0), Quaternion(0, 0, pose_array[2], pose_array[3]))
        marker.scale.x = 1.0; marker.scale.y = 0.2; marker.scale.z = 0.2
        if GoalName.startswith('S'): marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 1.0, 0.0, 0.8
        else: marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.0, 1.0, 0.0, 0.8
        self.Marker_Pub.publish(marker)
        text_marker = Marker(); text_marker.action = Marker.ADD; text_marker.header.frame_id = 'map'; text_marker.header.stamp = rospy.Time.now()
        text_marker.ns = "waypoints_text"; text_marker.id = marker_id; text_marker.type = Marker.TEXT_VIEW_FACING; text_marker.lifetime = rospy.Duration()
        text_marker.pose.position.x = pose_array[0]; text_marker.pose.position.y = pose_array[1]; text_marker.pose.position.z = 0.5; text_marker.scale.z = 0.5
        text_marker.color.a = 1.0; text_marker.color.r = 1.0; text_marker.color.g = 1.0; text_marker.color.b = 1.0; text_marker.text = GoalName
        self.TextMarker_Pub.publish(text_marker)

if __name__ == '__main__':
    try:
        rospy.init_node('TopologyMap_server')
        server = TopologyMapAction(rospy.get_name())
        rospy.sleep(0.5) 
        marker_viewer = MarkerViewer(server.waypoints)
        rospy.spin()
    except rospy.ROSInterruptException: pass