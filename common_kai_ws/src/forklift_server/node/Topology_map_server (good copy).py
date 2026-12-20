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
        self.robot_pose = None # 這是來自 Odom 的原始位姿，保留給自轉邏輯使用

        # 【修改 1】: 初始化 TF 監聽器，解決座標系不一致問題
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # lio-sam odometry (保留這個 callback 主要是為了 self_spin 的角度累積運算)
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
        self.switch_distance_threshold = rospy.get_param("~switch_distance_threshold", 1.2) 

        rospy.loginfo(f"快速通過點的切換距離閾值: {self.switch_distance_threshold} 公尺")
        self.trigger = True; self.pre_odom = 0.0; self.odom_pass = 0.0

    def odom_callback(self, msg):
        # 這個 callback 仍然需要，因為原地自轉 (self_spin) 需要計算相對角度變化
        self.robot_pose = msg.pose.pose
        yaw_r = self.get_yaw_from_quaternion(self.robot_pose.orientation)
        if not self.trigger: 
            self.pre_odom = yaw_r; self.odom_pass = 0.0; self.trigger = True
        
        angle_diff = yaw_r - self.pre_odom
        if angle_diff > math.pi:
            angle_diff -= 2 * math.pi
        elif angle_diff < -math.pi:
            angle_diff += 2 * math.pi
            
        self.odom_pass += angle_diff
        self.pre_odom = yaw_r

    # 【修改 2】: 新增一個函式，透過 TF 獲取機器人在 Map 座標系下的真實位置
    def get_current_pose(self):
        try:
            # 查詢 map 到 base_link 的轉換
            # 如果你的機器人基座 frame 不是 base_link，請修改第二個參數 (例如 'chassis_link' 或 'base_footprint')
            trans = self.tf_buffer.lookup_transform('map', 'base_link', rospy.Time(0), rospy.Duration(0.1))
            
            p = Pose()
            p.position.x = trans.transform.translation.x
            p.position.y = trans.transform.translation.y
            p.position.z = trans.transform.translation.z
            p.orientation = trans.transform.rotation
            return p
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException):
            # 如果暫時拿不到 TF，回傳 None
            return None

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
        try:
            import tf
            euler = tf.transformations.euler_from_quaternion([quaternion.x, quaternion.y, quaternion.z, quaternion.w])
            return euler[2] # yaw
        except (ImportError, AttributeError):
             return math.atan2(2 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y), 1 - 2 * (quaternion.y**2 + quaternion.z**2))

    def self_spin(self, z2, w2):
        rospy.loginfo("執行手動原地自轉...")
        self.move_base_client.cancel_all_goals(); rospy.sleep(0.2)
        
        # 重置累積角度變數
        self.trigger = False; self.odom_pass = 0.0; rospy.sleep(0.1)
        
        # 【修改重點 1】：不再依賴 self.robot_pose (Odom)，改用 TF 抓 Map 上的真實朝向
        # 如果 TF 暫時抓不到，就稍微等一下
        current_map_pose = None
        for _ in range(10):
            current_map_pose = self.get_current_pose()
            if current_map_pose: break
            rospy.sleep(0.1)
            
        if current_map_pose is None: 
            rospy.logerr("無法自轉：無法獲取機器人在 Map 上的位置 (TF Error)！")
            return

        # 【修改重點 2】：yaw_1 現在是真正的地圖絕對角度
        yaw_1 = self.get_yaw_from_quaternion(current_map_pose.orientation)
        
        # yaw_2 是目標點的地圖絕對角度
        yaw_2 = self.get_yaw_from_quaternion(Quaternion(0, 0, z2, w2))
        
        # 計算兩者在地圖座標系下的差值，這才是真正的「需要旋轉的角度」
        desire_angle = yaw_2 - yaw_1
        
        # 角度正規化 (-pi ~ pi)
        if desire_angle > math.pi: desire_angle -= 2 * math.pi
        elif desire_angle < -math.pi: desire_angle += 2 * math.pi
        
        rospy.loginfo(f"自轉目標: 當前角度 {math.degrees(yaw_1):.1f} -> 目標角度 {math.degrees(yaw_2):.1f} (需轉 {math.degrees(desire_angle):.1f} 度)")

        speed = Twist(); rate = rospy.Rate(100)
        
        # 【迴圈邏輯不變】：這裡依然使用 odom_pass 來控制旋轉過程
        # 因為雖然 Odom 的絕對值不準，但它的「相對變化量」(轉了幾度) 是最準且最快的
        while abs(self.odom_pass) < abs(desire_angle) and not rospy.is_shutdown():
            if self._as.is_active() and self._as.is_preempt_requested():
                rospy.logwarn("自轉被中斷。"); break
            
            error = desire_angle - self.odom_pass
            speed.angular.z = error * 1.5 
            speed.angular.z = max(-0.75, min(0.75, speed.angular.z))
            
            # 增加死區判斷，避免微小誤差導致震盪
            if abs(error) < 0.035: # 約 2 度
                rospy.loginfo("角度已在容忍度內，停止自轉。")
                break

            self.cmd_pub.publish(speed); rate.sleep()
        
        self.cmd_pub.publish(Twist()); self.trigger = True; rospy.loginfo("手動原地自轉完成。")

    def execute_cb(self, msg):
        rospy.loginfo(f'TopologyMap 收到目標: {msg.goal}')
        if not msg.goal: rospy.logwarn("目標為空"); self._as.set_aborted(); return
        
        # 等待 Odom 和 TF 準備就緒
        while (self.robot_pose is None or self.get_current_pose() is None) and not rospy.is_shutdown():
            rospy.loginfo("等待初始姿態 (Odom & TF)..."); rospy.sleep(0.5)
            if self._as.is_preempt_requested(): return 
        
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
                monitor_rate = rospy.Rate(20)
                while not rospy.is_shutdown():
                    if self._as.is_preempt_requested():
                        rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted()
                        return

                    # 【修改 3】: 使用 get_current_pose() 取代 self.robot_pose
                    # 這樣計算出的距離才是 Map 座標系下的正確距離
                    current_map_pose = self.get_current_pose()
                    if current_map_pose is None:
                        monitor_rate.sleep()
                        continue

                    distance_to_target = self.calculate_distance(current_map_pose, goal_to_send.target_pose.pose)
                    
                    if distance_to_target < self.switch_distance_threshold:
                        rospy.loginfo(f"航點 {target_waypoint_name} 已接近 (距離 {distance_to_target:.2f}m)，切換到下一個。")
                        break
                    
                    monitor_rate.sleep()
            else: # 對於 P 點
                rospy.loginfo(f"航點 {target_waypoint_name} 是 P 點，等待精準抵達...")
                self.move_base_client.wait_for_result()
                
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
class MarkerViewer():
    def __init__(self, waypoints_data):
        self.waypoints = waypoints_data
        rospy.loginfo("啟動 Marker 視覺化")
        
        self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=10)
        self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=10)

        rospy.Timer(rospy.Duration(1.0), self.publish_all_markers, oneshot=True)

    def publish_all_markers(self, event=None):
        rospy.loginfo("正在發布所有航點 Markers...")
        for i, name in enumerate(self.waypoints):
            self.publish_marker(name, i)
            rospy.sleep(0.01)
        rospy.loginfo("Markers 發布完成。")

    def publish_marker(self, GoalName, marker_id):
        # Arrow Marker
        marker = Marker()
        marker.action = Marker.ADD
        marker.header.frame_id = 'map'
        marker.header.stamp = rospy.Time.now()
        
        marker.ns = "waypoints_arrows" 
        marker.id = marker_id
        
        marker.type = Marker.ARROW
        marker.lifetime = rospy.Duration()
        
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
        
        text_marker.ns = "waypoints_text"
        text_marker.id = marker_id
        
        text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.lifetime = rospy.Duration()
        
        text_marker.pose.position.x = pose_array[0]
        text_marker.pose.position.y = pose_array[1]
        text_marker.pose.position.z = 0.5 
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
        
        rospy.sleep(0.5) 
        
        marker_viewer = MarkerViewer(server.waypoints)
        
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("TopologyMap_server 節點已關閉。")