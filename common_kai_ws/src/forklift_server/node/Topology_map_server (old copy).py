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

# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

# # ==============================================================================
# # TopologyMap 類別 - 無需修改
# # ==============================================================================
# class TopologyMap():
#     def __init__(self, start_node):
#         self.start_node  = start_node
#     def path(self, goal, graph):
#         print("Path from {} to {}:".format(self.start_node, goal))
#         self.parent, self.distance=self.dijkstra(graph,self.start_node)
#         path=self.distance_path(self.parent, goal)
#         self.start_node = goal
#         return path
#     def init_distance(self, graph,s):
#         self.distance={s:0};
#         for vertex in graph:
#             if vertex !=s: self.distance[vertex]=math.inf
#         return self.distance
#     def dijkstra(self,graph,s):
#         pqueue=[]; heapq.heappush(pqueue,(0,s)); seen=set(); self.parent={s:None}
#         self.distance=self.init_distance(graph,s)
#         while (len(pqueue)>0):
#             pair=heapq.heappop(pqueue); dist=pair[0]; vertex=pair[1]; seen.add(vertex)
#             nodes=graph[vertex].keys()
#             for w in nodes:
#                 if w not in seen:
#                     if dist+graph[vertex][w]<self.distance[w]:
#                         heapq.heappush(pqueue,(dist+graph[vertex][w],w)); self.parent[w]=vertex
#                         self.distance[w]=dist+graph[vertex][w]
#         return self.parent,self.distance
#     def distance_path(self, parent, end):
#         path=[end]
#         while parent[end] != None:
#             path.append(parent[end])
#             end = parent[end]
#         path.reverse()
#         return path

# # ==============================================================================
# # TopologyMapAction 類別
# # ==============================================================================
# class TopologyMapAction():
#     _result = forklift_server.msg.TopologyMapResult()
#     _feedback = forklift_server.msg.TopologyMapFeedback()

#     def __init__(self, name):
#         self._action_name = name        
#         self.init_param()
#         self.TopologyMap = TopologyMap(self.start_node)
#         self.robot_pose = None
        
#         rospy.Subscriber('/lio_sam/mapping/odometry', Odometry, self.odom_callback, queue_size=1)
        
#         # 【新增】: 直接訂閱 Rviz 的 "2D Nav Goal" Topic
#         rospy.Subscriber('/goal', PoseStamped, self.rviz_goal_callback, queue_size=1)
        
#         self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size=1)
#         self.move_base_client = actionlib.SimpleActionClient('move_base',MoveBaseAction)
#         rospy.loginfo("正在等待 move_base action server...")
#         self.move_base_client.wait_for_server()
#         rospy.loginfo("已成功連接到 move_base action server！")
#         self._as = actionlib.SimpleActionServer(self._action_name, forklift_server.msg.TopologyMapAction, execute_cb=self.execute_cb, auto_start = False)
#         self._as.start()
#         rospy.loginfo("TopologyMap Action Server 已啟動。")

#     def init_param(self):
#         self.start_node = rospy.get_param(rospy.get_name() + "/start_node", "P1")
#         self.waypoints = rospy.get_param(rospy.get_name() + "/waypoints")
#         self.graph = rospy.get_param(rospy.get_name() + "/graph")
#         self.switch_distance_threshold = rospy.get_param("~switch_distance_threshold", 3.0) # 1.8   2.0 
#         rospy.loginfo(f"快速通過點的切換距離閾值: {self.switch_distance_threshold} 公尺")
#         self.trigger = True; self.pre_odom = 0.0; self.odom_pass = 0.0

#     def odom_callback(self, msg):
#         self.robot_pose = msg.pose.pose
#         yaw_r = self.get_yaw_from_quaternion(self.robot_pose.orientation)
#         if(self.trigger == False): self.pre_odom = yaw_r; self.odom_pass = 0.0; self.trigger = True
#         if(abs(yaw_r - self.pre_odom) > 1): pass
#         else: self.odom_pass += (yaw_r - self.pre_odom)
#         self.pre_odom = yaw_r

#     def calculate_distance(self, pose1, pose2):
#         return math.sqrt((pose1.position.x - pose2.position.x)**2 + (pose1.position.y - pose2.position.y)**2)

#     def create_move_base_goal_from_waypoint(self, waypoint_name):
#         pose_array = self.waypoints[waypoint_name]
#         goal = MoveBaseGoal()
#         goal.target_pose.header.frame_id = "map"
#         goal.target_pose.header.stamp = rospy.Time.now()
#         goal.target_pose.pose = Pose(Point(pose_array[0], pose_array[1], 0), Quaternion(0, 0, pose_array[2], pose_array[3]))
#         return goal

#     # 【新增】: 一個新的函式，專門用來處理來自 Rviz 的目標
#     def rviz_goal_callback(self, msg):
#         rospy.loginfo("收到來自 Rviz 的新目標！")
        
#         # 立即取消當前正在執行的任何多點導航任務
#         if self._as.is_active():
#             rospy.logwarn("正在取消當前的拓撲地圖導航任務...")
#             self._as.set_preempted()

#         # 將收到的 PoseStamped 訊息轉換為 MoveBaseGoal
#         goal = MoveBaseGoal()
#         goal.target_pose = msg # PoseStamped 可以直接賦值給 target_pose
        
#         rospy.loginfo("正在前往 Rviz 指定的單點目標...")
#         self.move_base_client.send_goal_and_wait(goal)
#         rospy.loginfo("已抵達 Rviz 指定的單點目標。")

#     def get_yaw_from_quaternion(self, quaternion):
#         return math.atan2(2 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y), 1 - 2 * (quaternion.y**2 + quaternion.z**2))

#     def self_spin(self, z2, w2):
#         rospy.loginfo("執行手動原地自轉...")
#         self.move_base_client.cancel_all_goals(); rospy.sleep(0.2)
#         self.trigger = False; self.odom_pass = 0.0; rospy.sleep(0.1)
#         if self.robot_pose is None: rospy.logerr("無法自轉，姿態未知！"); return
#         yaw_1 = self.get_yaw_from_quaternion(self.robot_pose.orientation)
#         yaw_2 = math.atan2(2 * w2 * z2, w2 * w2 - z2 * z2)
#         if(yaw_2 < 0): yaw_2 += 2 * math.pi
#         desire_angle = yaw_2 - yaw_1
#         if(desire_angle > math.pi): desire_angle -= 2 * math.pi
#         elif(desire_angle < -math.pi): desire_angle += 2 * math.pi
#         speed = Twist(); rate = rospy.Rate(100)
#         while(abs(self.odom_pass) < abs(desire_angle) and not rospy.is_shutdown()):
#             if self._as.is_preempt_requested(): rospy.logwarn("自轉被中斷。"); self.cmd_pub.publish(Twist()); return
#             error = desire_angle - self.odom_pass; speed.angular.z = error * 1.0
#             speed.angular.z = max(-0.75, min(0.75, speed.angular.z))
#             if 0 < speed.angular.z < 0.05: speed.angular.z = 0.05
#             if -0.05 < speed.angular.z < 0: speed.angular.z = -0.05
#             self.cmd_pub.publish(speed); rate.sleep()
#         self.cmd_pub.publish(Twist()); self.trigger = True; rospy.loginfo("手動原地自轉完成。")

#     def execute_cb(self, msg):
#         rospy.loginfo(f'TopologyMap 收到目標: {msg.goal}')
#         if not msg.goal: rospy.logwarn("目標為空"); self._as.set_aborted(); return
#         while self.robot_pose is None and not rospy.is_shutdown():
#             rospy.loginfo("等待初始姿態..."); rospy.sleep(0.5)
        
#         path = self.TopologyMap.path(msg.goal, self.graph)
#         rospy.loginfo(f"計算出的路徑: {' -> '.join(path)}")

#         for current_waypoint_index, target_waypoint_name in enumerate(path):
#             if self._as.is_preempt_requested():
#                 rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return

#             is_inplace_rotation = False
#             if current_waypoint_index > 0:
#                 prev_waypoint_name = path[current_waypoint_index - 1]
#                 if (self.waypoints[target_waypoint_name][0] == self.waypoints[prev_waypoint_name][0] and
#                     self.waypoints[target_waypoint_name][1] == self.waypoints[prev_waypoint_name][1]):
#                     is_inplace_rotation = True
            
#             if is_inplace_rotation:
#                 self.self_spin(self.waypoints[target_waypoint_name][2], self.waypoints[target_waypoint_name][3])
#                 if self._as.is_preempt_requested(): rospy.loginfo("任務被中斷。"); self._as.set_preempted(); return
                
#                 #【*** 唯一的修改點 ***】: 在自轉完成後，加入您期望的 2 秒延遲
#                 rospy.loginfo("自轉後延遲 2 秒..."); 
#                 rospy.sleep(2.0)
#                 # ==========================================================

#                 continue

#             use_fast_pass = target_waypoint_name.startswith('S')
#             rospy.loginfo(f"正在前往航點: {target_waypoint_name} (快速通過: {use_fast_pass})")
#             goal_to_send = self.create_move_base_goal_from_waypoint(target_waypoint_name)
#             self.move_base_client.send_goal(goal_to_send)

#             if use_fast_pass:
#                 while not rospy.is_shutdown():
#                     if self._as.is_preempt_requested(): rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return
#                     if self.robot_pose is None: rospy.sleep(0.1); continue
#                     distance_to_target = self.calculate_distance(self.robot_pose, goal_to_send.target_pose.pose)
#                     if distance_to_target < self.switch_distance_threshold: rospy.loginfo(f"航點 {target_waypoint_name} 已接近，切換到下一個。"); break
#                     rospy.sleep(0.1)
#             else:
#                 rospy.loginfo(f"航點 {target_waypoint_name} 是 P 點，等待精準抵達...")
#                 self.move_base_client.wait_for_result()
#                 rospy.loginfo("已抵達。")
#                 rospy.loginfo("延遲 1 秒..."); rospy.sleep(1.0) 
        
#         if not self._as.is_preempt_requested():
#             rospy.logwarn('TopologyMap 路徑執行成功！')
#             self._result.result = 'success'
#             self._as.set_succeeded(self._result)

# # ==============================================================================
# # MarkerViewer 類別 - 無需修改
# # ==============================================================================
# class MarkerViewer():
#     def __init__(self, waypoints_data):
#         self.waypoints = waypoints_data; rospy.loginfo("啟動 Marker 視覺化")
#         self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=100)
#         self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=100)
#     def PublishMarker(self, GoalName):
#         marker = Marker(); marker.action = Marker.ADD; marker.header.frame_id = 'map'; marker.header.stamp = rospy.Time.now(); marker.lifetime = rospy.Duration(); marker.ns = GoalName; marker.id = 0; marker.type = Marker.ARROW
#         marker.pose.position.x = self.waypoints[GoalName][0]; marker.pose.position.y = self.waypoints[GoalName][1]; marker.pose.position.z = 0.0
#         marker.pose.orientation.x=0.0; marker.pose.orientation.y=0.0; marker.pose.orientation.z=self.waypoints[GoalName][2]; marker.pose.orientation.w=self.waypoints[GoalName][3]
#         marker.scale.x = 1.0; marker.scale.y = 0.2; marker.scale.z = 0.1
#         if GoalName.startswith('S'): marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 1.0, 0.0, 0.8
#         else: marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.0, 1.0, 0.0, 0.8
#         self.Marker_Pub.publish(marker)
#         text_marker = Marker(); text_marker.action = Marker.ADD; text_marker.header.frame_id = 'map'; text_marker.header.stamp = rospy.Time.now(); text_marker.lifetime = rospy.Duration(); text_marker.ns = GoalName + "_text"; text_marker.id = 1; text_marker.type = Marker.TEXT_VIEW_FACING
#         text_marker.pose.position.x = self.waypoints[GoalName][0]; text_marker.pose.position.y = self.waypoints[GoalName][1]; text_marker.pose.position.z = 0.5; text_marker.scale.z = 0.5
#         text_marker.color.r, text_marker.color.g, text_marker.color.b, text_marker.color.a = 1.0, 1.0, 1.0, 1.0; text_marker.text = GoalName
#         self.TextMarker_Pub.publish(text_marker)

# if __name__ == '__main__':
#     rospy.init_node('TopologyMap_server')
#     server = TopologyMapAction(rospy.get_name())
#     rospy.sleep(1.0) 
#     marker_viewer = MarkerViewer(server.waypoints)
#     for i in server.waypoints:
#         marker_viewer.PublishMarker(i)
#         rospy.sleep(0.3)
    # rospy.spin()



# ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~


# ==============================================================================
# TopologyMap 類別 - 負責路徑規劃
# ==============================================================================
class TopologyMap():
    """
    處理拓樸地圖的路徑規劃，使用 Dijkstra 算法找到最短路徑。
    """
    def __init__(self, start_node):
        self.start_node  = start_node
        
    def path(self, goal, graph):
        print("Path from {} to {}:".format(self.start_node, goal))
        parent_map, _ = self.dijkstra(graph, self.start_node)
        path = self.reconstruct_path(parent_map, goal)
        self.start_node = goal
        return path
        
    def init_distance(self, graph, s):
        distance = {s: 0}
        for vertex in graph:
            if vertex != s:
                distance[vertex] = math.inf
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
            
            # 檢查 vertex 是否在 graph 中，以防萬一
            if vertex not in graph:
                rospy.logerr(f"拓樸地圖錯誤：節點 '{vertex}' 不在圖中！")
                continue
                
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
        while parent.get(end) is not None:
            path.append(parent[end])
            end = parent[end]
        path.reverse()
        return path

# ==============================================================================
# TopologyMapAction 類別 - 核心邏輯
# ==============================================================================
class TopologyMapAction():
    """
    主要的 Action Server，負責接收導航指令並協調所有模組來完成任務。
    """
    _result = forklift_server.msg.TopologyMapResult()
    _feedback = forklift_server.msg.TopologyMapFeedback()

    def __init__(self, name):
        self._action_name = name        
        self.init_param()
        self.TopologyMap = TopologyMap(self.start_node)
        self.robot_pose = None


        # fast-lio
        # rospy.Subscriber('/odometry/filtered', Odometry, self.odom_callback, queue_size=1)

        # lio-sam
        rospy.Subscriber('/lio_sam/mapping/odometry', Odometry, self.odom_callback, queue_size=1)

        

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
        self.waypoints = rospy.get_param(rospy.get_name() + "/waypoints")
        self.graph = rospy.get_param(rospy.get_name() + "/graph")
        # self.switch_distance_threshold = rospy.get_param("~switch_distance_threshold", 3.0) 
        self.switch_distance_threshold = rospy.get_param("~switch_distance_threshold", 1.2) 

        rospy.loginfo(f"快速通過點的切換距離閾值: {self.switch_distance_threshold} 公尺")
        self.trigger = True; self.pre_odom = 0.0; self.odom_pass = 0.0

    def odom_callback(self, msg):
        self.robot_pose = msg.pose.pose
        yaw_r = self.get_yaw_from_quaternion(self.robot_pose.orientation)
        if not self.trigger: 
            self.pre_odom = yaw_r; self.odom_pass = 0.0; self.trigger = True
        
        # 處理角度的環繞問題 (例如從 359度 -> 1度)
        angle_diff = yaw_r - self.pre_odom
        if angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        elif angle_diff < -math.pi:
            angle_diff += 2 * math.pi
            
        self.odom_pass += angle_diff
        self.pre_odom = yaw_r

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
        if self._as.is_active():
            rospy.logwarn("正在取消當前的拓撲地圖導航任務...")
            self._as.set_preempted()

        goal = MoveBaseGoal()
        goal.target_pose = msg
        rospy.loginfo("正在前往 Rviz 指定的單點目標...")
        self.move_base_client.send_goal_and_wait(goal)
        rospy.loginfo("已抵達 Rviz 指定的單點目標。")

    def get_yaw_from_quaternion(self, quaternion):
        # tf.transformations.euler_from_quaternion (更穩健)
        # return math.atan2(2 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y), 1 - 2 * (quaternion.y**2 + quaternion.z**2))
        try:
            import tf
            euler = tf.transformations.euler_from_quaternion([quaternion.x, quaternion.y, quaternion.z, quaternion.w])
            return euler[2] # yaw
        except (ImportError, AttributeError):
             # Fallback to manual calculation if tf is not available
             return math.atan2(2 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y), 1 - 2 * (quaternion.y**2 + quaternion.z**2))

    

    def self_spin(self, z2, w2):
        rospy.loginfo("執行手動原地自轉...")
        self.move_base_client.cancel_all_goals(); rospy.sleep(0.2)
        self.trigger = False; self.odom_pass = 0.0; rospy.sleep(0.1)
        if self.robot_pose is None: rospy.logerr("無法自轉，姿態未知！"); return

        yaw_1 = self.get_yaw_from_quaternion(self.robot_pose.orientation)
        yaw_2 = self.get_yaw_from_quaternion(Quaternion(0, 0, z2, w2))
        
        desire_angle = yaw_2 - yaw_1
        if desire_angle > math.pi: desire_angle -= 2 * math.pi
        elif desire_angle < -math.pi: desire_angle += 2 * math.pi
        
        speed = Twist(); rate = rospy.Rate(100)
        while abs(self.odom_pass) < abs(desire_angle) and not rospy.is_shutdown():
            if self._as.is_active() and self._as.is_preempt_requested():
                rospy.logwarn("自轉被中斷。"); break
            
            error = desire_angle - self.odom_pass
            speed.angular.z = error * 1.5 # 增加一點 P-gain
            speed.angular.z = max(-0.75, min(0.75, speed.angular.z))
            
            # 增加一個小的容忍度，避免永遠無法到達
            if abs(error) < 0.035: # 約 2 度
                rospy.loginfo("角度已在容忍度內，停止自轉。")
                break

            self.cmd_pub.publish(speed); rate.sleep()
        
        self.cmd_pub.publish(Twist()); self.trigger = True; rospy.loginfo("手動原地自轉完成。")

    def execute_cb(self, msg):
        rospy.loginfo(f'TopologyMap 收到目標: {msg.goal}')
        if not msg.goal: rospy.logwarn("目標為空"); self._as.set_aborted(); return
        
        while self.robot_pose is None and not rospy.is_shutdown():
            rospy.loginfo("等待初始姿態..."); rospy.sleep(0.5)
            if self._as.is_preempt_requested(): return # 允許在等待時被中斷
        
        path = self.TopologyMap.path(msg.goal, self.graph)
        rospy.loginfo(f"計算出的路徑: {' -> '.join(path)}")

        for i, target_waypoint_name in enumerate(path):
            if self._as.is_preempt_requested():
                rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return

            # 判斷是否為自轉點
            is_inplace_rotation = False
            if i > 0:
                prev_waypoint_name = path[i - 1]
                if (self.waypoints[target_waypoint_name][:2] == self.waypoints[prev_waypoint_name][:2]):
                    is_inplace_rotation = True
            
            if is_inplace_rotation:
                self.self_spin(self.waypoints[target_waypoint_name][2], self.waypoints[target_waypoint_name][3])
                rospy.loginfo("自轉後延遲 2 秒..."); rospy.sleep(2.0)
                continue

            # 判斷是否為快速通過點
            is_fast_pass = target_waypoint_name.startswith('S')
            rospy.loginfo(f"正在前往航點: {target_waypoint_name} (快速通過: {is_fast_pass})")
            goal_to_send = self.create_move_base_goal_from_waypoint(target_waypoint_name)
            self.move_base_client.send_goal(goal_to_send)

            if is_fast_pass:
                # 使用 rospy.Rate(20) 來實現每秒 20 次的高頻率檢查
                monitor_rate = rospy.Rate(20)
                while not rospy.is_shutdown():
                    if self._as.is_preempt_requested():
                        rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted()
                        return

                    if self.robot_pose is None:
                        monitor_rate.sleep()
                        continue

                    distance_to_target = self.calculate_distance(self.robot_pose, goal_to_send.target_pose.pose)
                    
                    if distance_to_target < self.switch_distance_threshold:
                        rospy.loginfo(f"航點 {target_waypoint_name} 已接近 (距離 {distance_to_target:.2f}m)，切換到下一個。")
                        break
                    
                    monitor_rate.sleep()
            else: # 對於 P 點
                rospy.loginfo(f"航點 {target_waypoint_name} 是 P 點，等待精準抵達...")
                self.move_base_client.wait_for_result()
                
                # 抵達後檢查狀態，若失敗則中止整個任務
                if self.move_base_client.get_state() != actionlib.GoalStatus.SUCCEEDED:
                    rospy.logerr(f"前往 {target_waypoint_name} 失敗！狀態碼: {self.move_base_client.get_state()}")
                    self._as.set_aborted(text=f"Failed to reach {target_waypoint_name}")
                    return

                rospy.loginfo("已抵達。")
                rospy.loginfo("延遲 1 秒..."); rospy.sleep(1.0) 
        
        if not self._as.is_preempt_requested():
            rospy.logwarn('TopologyMap 路徑執行成功！')
            self._result.result = 'success'
            self._as.set_succeeded(self._result)

# ==============================================================================
# MarkerViewer 類別 - 負責 RViz 可視化
# ==============================================================================
# class MarkerViewer():
#     def __init__(self, waypoints_data):
#         self.waypoints = waypoints_data
#         rospy.loginfo("啟動 Marker 視覺化")
#         # 讓 latch=True，這樣可以確保最後一個發布的消息被保留，供新的訂閱者使用
#         # self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=10, latch=True) 
#         # self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=10, latch=True)
#         self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=10)
#         self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=10)

#         # 【✅ 核心修改 ✅】: 創建一個定時器，每 2 秒調用一次 publish_all_markers 函數
#         # duration=rospy.Duration(2.0) 表示每 2 秒執行一次
#         # oneshot=True 表示這個定時器只執行一次。如果想持續發布，可以設為 False。
#         # 這裡我們先用 oneshot=True，在節點啟動 1 秒後發布一次，確保連接已建立。
#         rospy.Timer(rospy.Duration(1.0), self.publish_all_markers, oneshot=True)

#     def publish_all_markers(self, event=None): # 定時器的回調函數需要一個 event 參數
#         rospy.loginfo("正在發布所有航點 Markers...")
#         for name in self.waypoints:
#             self.publish_marker(name)
#             # 在循環中短暫休眠是個好習慣，避免瞬間發送大量數據
#             rospy.sleep(0.01) 
#         rospy.loginfo("Markers 發布完成。")

#     def publish_marker(self, GoalName):
#         # Arrow Marker
#         marker = Marker(); marker.action = Marker.ADD; marker.header.frame_id = 'map'; 
#         marker.header.stamp = rospy.Time.now(); marker.ns = GoalName; marker.id = 0
#         marker.type = Marker.ARROW; marker.lifetime = rospy.Duration()
        
#         pose_array = self.waypoints[GoalName]
#         marker.pose = Pose(Point(pose_array[0], pose_array[1], 0), Quaternion(0, 0, pose_array[2], pose_array[3]))
        
#         marker.scale.x = 1.0; marker.scale.y = 0.2; marker.scale.z = 0.2
        
#         if GoalName.startswith('S'): # S 點為黃色
#             marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 1.0, 0.0, 0.8
#         else: # P 點為綠色
#             marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.0, 1.0, 0.0, 0.8
#         self.Marker_Pub.publish(marker)

#         # Text Marker
#         text_marker = Marker(); text_marker.action = Marker.ADD; text_marker.header.frame_id = 'map'
#         text_marker.header.stamp = rospy.Time.now(); text_marker.ns = GoalName + "_text"; text_marker.id = 1
#         text_marker.type = Marker.TEXT_VIEW_FACING; text_marker.lifetime = rospy.Duration()
        
#         text_marker.pose.position.x = pose_array[0]; text_marker.pose.position.y = pose_array[1]; text_marker.pose.position.z = 0.5
#         text_marker.scale.z = 0.5; text_marker.color.a = 1.0; text_marker.color.r = 1.0; text_marker.color.g = 1.0; text_marker.color.b = 1.0
#         text_marker.text = GoalName
#         self.TextMarker_Pub.publish(text_marker)


class MarkerViewer():
    def __init__(self, waypoints_data):
        self.waypoints = waypoints_data
        rospy.loginfo("啟動 Marker 視覺化")
        
        # 1. 移除 latch=True，避免 Marker 互相覆蓋
        self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=10)
        self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=10)

        # 使用定時器，在節點啟動 1 秒後發布一次，確保 Rviz 有足夠時間建立連接
        rospy.Timer(rospy.Duration(1.0), self.publish_all_markers, oneshot=True)

    def publish_all_markers(self, event=None):
        rospy.loginfo("正在發布所有航點 Markers...")
        
        # 2. 使用 enumerate 來為每個 Marker 生成一個唯一的 ID
        for i, name in enumerate(self.waypoints):
            # 將這個唯一的 ID (i) 傳遞給發布函數
            self.publish_marker(name, i)
            rospy.sleep(0.01) # 短暫休眠，避免瞬間發送大量數據
            
        rospy.loginfo("Markers 發布完成。")

    # 3. 讓發布函數接收 marker_id 參數
    def publish_marker(self, GoalName, marker_id):
        # Arrow Marker
        marker = Marker()
        marker.action = Marker.ADD
        marker.header.frame_id = 'map'
        marker.header.stamp = rospy.Time.now()
        
        # 4. 使用固定 namespace 和唯一的 marker_id 來區分 Marker
        marker.ns = "waypoints_arrows"  # 所有箭頭使用同一個命名空間
        marker.id = marker_id           # 使用傳入的唯一 ID
        
        marker.type = Marker.ARROW
        marker.lifetime = rospy.Duration() # lifetime 0 表示永不消失
        
        pose_array = self.waypoints[GoalName]
        marker.pose = Pose(Point(pose_array[0], pose_array[1], 0), Quaternion(0, 0, pose_array[2], pose_array[3]))
        
        marker.scale.x = 1.0; marker.scale.y = 0.2; marker.scale.z = 0.2
        
        if GoalName.startswith('S'): # S 點為黃色
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 1.0, 0.0, 0.8
        else: # P 點為綠色
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.0, 1.0, 0.0, 0.8
            
        self.Marker_Pub.publish(marker)

        # Text Marker
        text_marker = Marker()
        text_marker.action = Marker.ADD
        text_marker.header.frame_id = 'map'
        text_marker.header.stamp = rospy.Time.now()
        
        # 5. 文字 Marker 也使用同樣的邏輯
        text_marker.ns = "waypoints_text" # 所有文字使用同一個命名空間
        text_marker.id = marker_id        # ID 與對應的箭頭保持一致
        
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.lifetime = rospy.Duration()
        
        text_marker.pose.position.x = pose_array[0]
        text_marker.pose.position.y = pose_array[1]
        text_marker.pose.position.z = 0.5 # 讓文字顯示在箭頭上方
        text_marker.scale.z = 0.5
        text_marker.color.a = 1.0; text_marker.color.r = 1.0; text_marker.color.g = 1.0; text_marker.color.b = 1.0
        text_marker.text = GoalName
        
        self.TextMarker_Pub.publish(text_marker)

# ==============================================================================
# 主程式入口
# ==============================================================================
if __name__ == '__main__':
    try:
        rospy.init_node('TopologyMap_server')
        server = TopologyMapAction(rospy.get_name())
        
        rospy.sleep(0.5) # 稍微等待 server 初始化完成
        
        # 【✅ 核心修改 ✅】: 只創建 MarkerViewer 物件即可，不需要再手動調用發布函數
        marker_viewer = MarkerViewer(server.waypoints)
        
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("TopologyMap_server 節點已關閉。")