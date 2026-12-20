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
# TopologyMap 類別
# ==============================================================================
class TopologyMap():
    def __init__(self, start_node):
        self.start_node  = start_node
    def path(self, goal):
        print("Path from {} to {}:".format(self.start_node, goal))
        self.parent, self.distance=self.dijkstra(graph,self.start_node)
        path=self.distance_path(graph,self.start_node,goal)
        self.start_node = goal
        return path
    def init_distance(self, graph,s):
        self.distance={s:0};
        for vertex in graph:
            if vertex !=s: self.distance[vertex]=math.inf
        return self.distance
    def dijkstra(self,graph,s):
        pqueue=[]; heapq.heappush(pqueue,(0,s)); seen=set(); self.parent={s:None}
        self.distance=self.init_distance(graph,s)
        while (len(pqueue)>0):
            pair=heapq.heappop(pqueue); dist=pair[0]; vertex=pair[1]; seen.add(vertex)
            nodes=graph[vertex].keys()
            for w in nodes:
                if w not in seen:
                    if dist+graph[vertex][w]<self.distance[w]:
                        heapq.heappush(pqueue,(dist+graph[vertex][w],w)); self.parent[w]=vertex
                        self.distance[w]=dist+graph[vertex][w]
        return self.parent,self.distance
    def distance_path(self,graph,s,end):
        self.parent, self.distance = self.dijkstra(graph, s); path=[end]
        while self.parent[end] !=None: path.append(self.parent[end]); end=self.parent[end]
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
        self.init_param()
        self.TopologyMap = TopologyMap(self.start_node)
        self.robot_pose = None
        rospy.Subscriber('/lio_sam/mapping/odometry', Odometry, self.odom_callback, queue_size=1)
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size = 1)
        self.move_base_client = actionlib.SimpleActionClient('move_base',MoveBaseAction)
        rospy.loginfo("正在等待 move_base action server...")
        self.move_base_client.wait_for_server()
        rospy.loginfo("已成功連接到 move_base action server！")
        self._as = actionlib.SimpleActionServer(self._action_name, forklift_server.msg.TopologyMapAction, execute_cb=self.execute_cb, auto_start = False)
        self._as.start()
        rospy.loginfo("TopologyMap Action Server 已啟動。")

    def init_param(self):
        global waypoints, graph
        self.start_node = rospy.get_param(rospy.get_name() + "/start_node", "P1")
        waypoints = rospy.get_param(rospy.get_name() + "/waypoints")
        graph = rospy.get_param(rospy.get_name() + "/graph")
        # === 簡化: 現在我們只需要一個參數 ===
        self.switch_distance_threshold = rospy.get_param("~switch_distance_threshold", 1.5)
        rospy.loginfo(f"快速通過點的切換距離閾值: {self.switch_distance_threshold} 公尺")
        # 用於自轉功能的參數
        self.trigger = True; self.pre_odom = 0.0; self.odom_pass = 0.0

    def odom_callback(self, msg):
        self.robot_pose = msg.pose.pose
        yaw_r = self.get_yaw_from_quaternion(self.robot_pose.orientation)
        if(self.trigger == False): self.pre_odom = yaw_r; self.odom_pass = 0.0; self.trigger = True
        if(abs(yaw_r - self.pre_odom) > 1): pass
        else: self.odom_pass = self.odom_pass + yaw_r - self.pre_odom
        self.pre_odom = yaw_r
        
    def calculate_distance(self, pose1, pose2):
        return math.sqrt((pose1.position.x - pose2.position.x)**2 + (pose1.position.y - pose2.position.y)**2)

    def create_move_base_goal(self, waypoint_name):
        pose_array = waypoints[waypoint_name]
        goal = MoveBaseGoal(); goal.target_pose.header.frame_id = "map"; goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose = Pose(Point(pose_array[0], pose_array[1], 0), Quaternion(0, 0, pose_array[2], pose_array[3]))
        return goal
        
    def get_yaw_from_quaternion(self, quaternion):
        return math.atan2(2 * (quaternion.w * quaternion.z + quaternion.x * quaternion.y), 1 - 2 * (quaternion.y**2 + quaternion.z**2))

    def self_spin(self, z2, w2):
        rospy.loginfo("執行原地自轉..."); self.trigger = False; self.odom_pass = 0.0; rospy.sleep(0.1)
        yaw_1 = self.get_yaw_from_quaternion(self.robot_pose.orientation); yaw_2 = math.atan2(2 * w2 * z2, w2 * w2 - z2 * z2)
        if(yaw_2 < 0): yaw_2 += 2 * math.pi
        desire_angle = yaw_2 - yaw_1
        if(desire_angle > math.pi): desire_angle -= 2 * math.pi
        elif(desire_angle < -math.pi): desire_angle += 2 * math.pi
        speed = Twist()
        while(abs(self.odom_pass) < abs(desire_angle) and not rospy.is_shutdown()):
            if(desire_angle >= 0): speed.angular.z = (desire_angle-self.odom_pass)*1.0
            else: speed.angular.z = (desire_angle-self.odom_pass)*1.0
            speed.angular.z = max(-0.75, min(0.75, speed.angular.z))
            if 0 < speed.angular.z < 0.05: speed.angular.z = 0.05
            if -0.05 < speed.angular.z < 0: speed.angular.z = -0.05
            self.cmd_pub.publish(speed); rospy.sleep(0.01)
        self.cmd_pub.publish(Twist()); self.trigger = True; rospy.loginfo("原地自轉完成。")

    def execute_cb(self, msg):
        rospy.loginfo(f'TopologyMap 收到目標: {msg.goal}')
        if not msg.goal: rospy.logwarn("收到的目標為空，任務中止。"); self._as.set_aborted(); return
        while self.robot_pose is None and not rospy.is_shutdown():
            rospy.loginfo("正在等待從里程計獲取初始機器人姿態..."); rospy.sleep(0.5)
        path = self.TopologyMap.path(msg.goal)
        rospy.loginfo(f"計算出的路徑: {' -> '.join(path)}")
        current_waypoint_index = 0
        while current_waypoint_index < len(path) and not rospy.is_shutdown():
            if self._as.is_preempt_requested():
                rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return
            
            target_waypoint_name = path[current_waypoint_index]

            # === 決策開始: 基於名稱的簡單規則 ===
            # 1. 檢查是否為原地自轉點
            is_inplace_rotation = False
            if current_waypoint_index > 0:
                prev_waypoint_name = path[current_waypoint_index - 1]
                if (waypoints[target_waypoint_name][0] == waypoints[prev_waypoint_name][0] and
                    waypoints[target_waypoint_name][1] == waypoints[prev_waypoint_name][1]):
                    is_inplace_rotation = True
            
            if is_inplace_rotation:
                self.self_spin(waypoints[target_waypoint_name][2], waypoints[target_waypoint_name][3])
                current_waypoint_index += 1
                continue

            # 2. 根據名稱決定是否快速通過
            # 規則: 只有名稱以 'S' 開頭的點，才會被快速通過。
            use_fast_pass = target_waypoint_name.startswith('S')
            # --- 決策結束 ---

            rospy.loginfo(f"正在前往航點: {target_waypoint_name} (快速通過: {use_fast_pass})")
            goal_to_send = self.create_move_base_goal(target_waypoint_name)
            self.move_base_client.send_goal(goal_to_send)

            if use_fast_pass:
                while not rospy.is_shutdown():
                    if self.robot_pose is None: rospy.sleep(0.1); continue
                    distance_to_target = self.calculate_distance(self.robot_pose, goal_to_send.target_pose.pose)
                    if distance_to_target < self.switch_distance_threshold:
                        rospy.loginfo(f"航點 {target_waypoint_name} 已接近，切換到下一個。"); break 
                    if self._as.is_preempt_requested():
                        rospy.loginfo("任務被中斷。"); self.move_base_client.cancel_all_goals(); self._as.set_preempted(); return
                    rospy.sleep(0.1)
            else:
                rospy.loginfo(f"航點 {target_waypoint_name} 是 P 點 (停車/轉彎/終點)，等待精準抵達...");
                self.move_base_client.wait_for_result()
                rospy.loginfo("已抵達。")
                
            current_waypoint_index += 1
            
        rospy.logwarn('TopologyMap 路徑執行成功！')
        self._result.result = 'success'; self._as.set_succeeded(self._result)

# ==============================================================================
# MarkerViewer 類別 - 使用逐點發布模式
# ==============================================================================
class MarkerViewer():
    def __init__(self):
        rospy.loginfo("啟動 Marker 視覺化")
        self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size=100)
        self.TextMarker_Pub = rospy.Publisher("/GoalNameMarker", Marker, queue_size=100)
        
    def PublishMarker(self, GoalName):
        marker = Marker(); marker.action = Marker.ADD; marker.header.frame_id = 'map'
        marker.header.stamp = rospy.Time.now(); marker.lifetime = rospy.Duration(); marker.ns = GoalName
        marker.id = 0; marker.type = Marker.ARROW
        marker.pose.position.x = waypoints[GoalName][0]; marker.pose.position.y = waypoints[GoalName][1]; marker.pose.position.z = 0.0
        marker.pose.orientation.x=0.0; marker.pose.orientation.y=0.0; marker.pose.orientation.z=waypoints[GoalName][2]; marker.pose.orientation.w=waypoints[GoalName][3]
        marker.scale.x = 1.0; marker.scale.y = 0.2; marker.scale.z = 0.1
        # === 根據名稱設定顏色，方便除錯 ===
        if GoalName.startswith('S'):
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 1.0, 0.0, 0.8 # S 點為黃色
        else:
            marker.color.r, marker.color.g, marker.color.b, marker.color.a = 0.0, 1.0, 0.0, 0.8 # P 點為綠色
        self.Marker_Pub.publish(marker)
        
        text_marker = Marker(); text_marker.action = Marker.ADD; text_marker.header.frame_id = 'map'
        text_marker.header.stamp = rospy.Time.now(); text_marker.lifetime = rospy.Duration(); text_marker.ns = GoalName + "_text"
        text_marker.id = 1; text_marker.type = Marker.TEXT_VIEW_FACING
        text_marker.pose.position.x = waypoints[GoalName][0]; text_marker.pose.position.y = waypoints[GoalName][1]; text_marker.pose.position.z = 0.5
        text_marker.scale.z = 0.5
        text_marker.color.r, text_marker.color.g, text_marker.color.b, text_marker.color.a = 1.0, 1.0, 1.0, 1.0
        text_marker.text = GoalName
        self.TextMarker_Pub.publish(text_marker)

if __name__ == '__main__':
    rospy.init_node('TopologyMap_server')
    server = TopologyMapAction(rospy.get_name())
    rospy.sleep(1.0) 
    MarkerViewer = MarkerViewer()
    for i in waypoints:
        MarkerViewer.PublishMarker(i)
        rospy.sleep(0.5)
    rospy.spin()