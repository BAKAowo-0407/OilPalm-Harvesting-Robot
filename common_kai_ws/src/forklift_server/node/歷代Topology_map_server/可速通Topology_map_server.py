#! /usr/bin/env python3
# -*- coding: utf-8 -*-
import rospy
import actionlib
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
import forklift_server.msg
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist, Pose
from visualization_msgs.msg import Marker
import tf2_ros
import heapq
import math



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
        self.distance={s:0}
        for vertex in graph:
            if vertex !=s:
                self.distance[vertex]=math.inf
        return self.distance

    def dijkstra(self,graph,s):
        pqueue=[]
        heapq.heappush(pqueue,(0,s))  
        seen=set()
        self.parent={s:None}
        self.distance=self.init_distance(graph,s)

        while (len(pqueue)>0):
            pair=heapq.heappop(pqueue)
            dist=pair[0]
            vertex=pair[1]
            seen.add(vertex)
            nodes=graph[vertex].keys()
            for w in nodes:
                if w not in seen:
                    if dist+graph[vertex][w]<self.distance[w]:
                        heapq.heappush(pqueue,(dist+graph[vertex][w],w))
                        self.parent[w]=vertex
                        self.distance[w]=dist+graph[vertex][w]
        return self.parent,self.distance

    def distance_path(self,graph,s,end):
        self.parent, self.distance = self.dijkstra(graph, s)
        path=[end]  
        while self.parent[end] !=None:
            path.append(self.parent[end])
            end=self.parent[end]
        path.reverse()  
        return path

class Navigation():
    def __init__(self):
        robot_pose = rospy.get_param(rospy.get_name() + "/robot_pose", "/robot_pose")
        self.client = actionlib.SimpleActionClient('move_base',MoveBaseAction)
        self.client.wait_for_server()
        rospy.Subscriber(robot_pose, Pose, self.get_pose, queue_size=1)
        self.cmd_pub = rospy.Publisher('/cmd_vel', Twist, queue_size = 1)
        
        # 【修改點 1】: 初始化機器人位置座標
        self.px, self.py = 0.0, 0.0
        self.rz, self.rw = 0.0, 0.0
        self.init_param()

    def send_move_goal(self, x, y, z, w):
        goal = MoveBaseGoal()
        goal.target_pose.header.frame_id = "map"
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.pose.position.x = x
        goal.target_pose.pose.position.y = y
        goal.target_pose.pose.orientation.z = z
        goal.target_pose.pose.orientation.w = w

        self.client.send_goal(goal)
        rospy.loginfo("Navigation goal sent for position: [x: %.2f, y: %.2f]", x, y)

    def wait_for_move_result(self):
        wait = self.client.wait_for_result()
        if not wait:
            rospy.logerr("Action server not available!")
            rospy.signal_shutdown("Action server not available!")
        else:
            return self.client.get_result()
    
    def init_param(self):    
        self.trigger = True
        self.pre_odom = 0.0
        self.odom_pass = 0.0
    
    # 【修改點 2】: 在 get_pose 中儲存 x, y 座標
    def get_pose(self, msg):
        self.px, self.py = msg.position.x, msg.position.y
        self.rz, self.rw = msg.orientation.z, msg.orientation.w
        
        yaw_r = math.atan2(2 * self.rw * self.rz, self.rw * self.rw - self.rz * self.rz)
        if(yaw_r < 0):
            yaw_r = yaw_r + 2 * math.pi

        if(self.trigger == False):
            self.pre_odom = yaw_r
            self.odom_pass = 0.0
            self.trigger = True
        if(abs(yaw_r - self.pre_odom) > 1):
            self.odom_pass = self.odom_pass
        else:
            self.odom_pass = self.odom_pass + yaw_r - self.pre_odom
        self.pre_odom = yaw_r

    def self_spin(self, z2, w2):
        self.trigger = False       
        self.odom_pass = 0.0
        rospy.sleep(0.1)

        yaw_1 = math.atan2(2 * self.rw * self.rz, self.rw * self.rw - self.rz * self.rz)
        if(yaw_1 < 0):
            yaw_1 = yaw_1 + 2 * math.pi
        yaw_2 = math.atan2(2 * w2 * z2, w2 * w2 - z2 * z2)
        if(yaw_2 < 0):
            yaw_2 = yaw_2 + 2 * math.pi

        desire_angle = yaw_2 - yaw_1
        if(desire_angle > math.pi):
            desire_angle = desire_angle - 2 * math.pi
        elif(desire_angle < -math.pi):
            desire_angle = desire_angle + 2 * math.pi

        speed = Twist()
        rate = rospy.Rate(100) # 100hz
        while(abs(self.odom_pass) < abs(desire_angle)):
            if(desire_angle >= 0):
                speed.angular.z = (desire_angle-self.odom_pass)*1.0
            else:
                speed.angular.z = (desire_angle-self.odom_pass)*1.0

            if speed.angular.z > 0.75: speed.angular.z = 0.75
            elif speed.angular.z < -0.75: speed.angular.z = -0.75
            elif 0 > speed.angular.z > -0.05: speed.angular.z = -0.05
            elif 0 < speed.angular.z < 0.05: speed.angular.z = 0.05
            self.cmd_pub.publish(speed)
            rate.sleep()
        
        self.cmd_pub.publish(Twist())
        self.trigger = True


class TopologyMapAction():
    _result = forklift_server.msg.TopologyMapResult()
    _feedback = forklift_server.msg.TopologyMapFeedback()

    def __init__(self, name):
        self._action_name = name        
        self.init_param()
        self.TopologyMap = TopologyMap(self.start_node)      
        self.Navigation = Navigation()
        self._as = actionlib.SimpleActionServer(self._action_name, forklift_server.msg.TopologyMapAction, execute_cb=self.execute_cb, auto_start = False)
        self._as.start()

    def init_param(self):
        global waypoints
        global graph
        self.start_node = rospy.get_param(rospy.get_name() + "/start_node", "LD3")
        waypoints = rospy.get_param(rospy.get_name() + "/waypoints")
        graph = rospy.get_param(rospy.get_name() + "/graph")
        self.last_target_pose = None
        # 【修改點 3】: 讀取 launch 檔中的距離閾值，若無則預設為 1.5 公尺
        self.switch_distance_threshold = rospy.get_param(rospy.get_name() + "/switch_distance_threshold", 1.5)
        rospy.loginfo("Switch distance threshold set to: %.2f meters", self.switch_distance_threshold)

    # 【新增】: 輔助函式，用於計算兩點之間的歐幾里得距離
    def calculate_distance(self, x1, y1, x2, y2):
        return math.sqrt((x1 - x2)**2 + (y1 - y2)**2)

    def execute_cb(self, msg):
        rospy.loginfo('TopologyMap receive command : %s' % (msg))
        if msg.goal != "" or (msg.target_name != "" and msg.target_pose == None):
            if msg.goal != "":
                path = self.TopologyMap.path(msg.goal)
                print(path)
            elif msg.target_name != "":
                path = [msg.target_name]

            # =========== 【修改點 4】: 徹底改造主迴圈的導航邏輯 ===========
            for i in range(len(path)):
                current_waypoint = path[i]
                
                # 檢查是否有新的目標請求，若有則中斷目前任務
                if self._as.is_preempt_requested():
                    rospy.logwarn('TopologyMap task preempted.')
                    self.Navigation.client.cancel_all_goals()
                    self._as.set_preempted()
                    return

                # 檢查是否為自轉點 (邏輯不變)
                if (i > 0 and (waypoints[current_waypoint][0] == waypoints[path[i-1]][0] and waypoints[current_waypoint][1] == waypoints[path[i-1]][1])):
                    rospy.loginfo('self_spin from %s to %s', path[i-1], current_waypoint)
                    self._feedback.feedback = str('self_spin from %s to %s' %(path[i-1], current_waypoint))
                    self._as.publish_feedback(self._feedback)
                    self.Navigation.self_spin(
                        waypoints[current_waypoint][2], waypoints[current_waypoint][3])
                    

                    # =========== 【關鍵修復】: 在手動自轉後加入短暫延遲 ===========
                    # 給予定位系統 (amcl, tf) 足夠的時間來更新機器人的姿態
                    # 避免 move_base 收到舊姿態而做出錯誤的二次旋轉
                    rospy.sleep(0.5)  # 等待 0.5 秒
                    # ==========================================================
    


                    continue
                
                # 對於所有移動點（P點和S點），都先發送目標
                rospy.loginfo('Navigating towards %s', current_waypoint)
                self._feedback.feedback = str('Navigating towards %s' % current_waypoint)
                self._as.publish_feedback(self._feedback)
                
                waypoint_pose = waypoints[current_waypoint]
                self.Navigation.send_move_goal(
                    waypoint_pose[0], waypoint_pose[1], 
                    waypoint_pose[2], waypoint_pose[3])
            
                # 判斷是否需要等待
                # 如果是 P 點 (或任何非 S 開頭的點) 或是路徑的最後一個點，則等待直到抵達
                if not current_waypoint.startswith('S') or i == len(path) - 1:
                    rospy.loginfo("Waiting for arrival at stopping point: %s", current_waypoint)
                    self.Navigation.wait_for_move_result()
                    rospy.loginfo("Arrived at: %s", current_waypoint)
                # 如果是 S 點 (且不是最後一個點)，則進入距離監控迴圈
                else:
                    rospy.loginfo("Approaching pass-through point: %s (non-stop)", current_waypoint)
                    while not rospy.is_shutdown():
                        # 檢查搶佔請求
                        if self._as.is_preempt_requested():
                            rospy.logwarn('TopologyMap task preempted during pass-through.')
                            self.Navigation.client.cancel_all_goals()
                            self._as.set_preempted()
                            return

                        current_dist = self.calculate_distance(
                            self.Navigation.px, self.Navigation.py,
                            waypoint_pose[0], waypoint_pose[1]
                        )
                        # 如果距離小於閾值，就跳出監控迴圈，去處理下一個點
                        if current_dist < self.switch_distance_threshold:
                            rospy.loginfo("Close enough to %s (dist: %.2f m), moving to next point.", current_waypoint, current_dist)
                            break
                        rospy.sleep(0.1) # 避免CPU空轉，每0.1秒檢查一次

        elif msg.target_pose != None:
            # 處理單一目標點的導航 (邏輯不變)
            posix, posity = msg.target_pose.position.x, msg.target_pose.position.y
            orienz, orienw = msg.target_pose.orientation.z, msg.target_pose.orientation.w

            if self.last_target_pose != None and self.last_target_pose.position.x == posix and self.last_target_pose.position.y == posity:
                self.Navigation.self_spin(orienz, orienw)
            else:
                self.Navigation.send_move_goal(posix, posity, orienz, orienw)
                self.Navigation.wait_for_move_result()

            if self.last_target_pose==None: self.last_target_pose=Pose()
            self.last_target_pose.position.x, self.last_target_pose.position.y = posix, posity
            self.last_target_pose.orientation.z, self.last_target_pose.orientation.w = orienz, orienw
        
        rospy.logwarn('TopologyMap Succeeded')
        self._result.result = 'success'
        self._as.set_succeeded(self._result)


class MarkerViewer():
    def __init__(self):
        rospy.loginfo("Start View Marker")
        self.Marker_Pub = rospy.Publisher("/GoalMarker", Marker, queue_size = 100)
        
    def PublishMarker(self, GoalName):
        marker = Marker()
        marker.action = Marker.ADD
        marker.header.frame_id = 'map'
        marker.header.stamp = rospy.Time.now()
        marker.lifetime = rospy.Duration()
        marker.ns = GoalName
        marker.id = 0
        marker.type = Marker.ARROW
        
        marker.pose.position.x = waypoints[GoalName][0]
        marker.pose.position.y = waypoints[GoalName][1]
        marker.pose.position.z = 0.0
        
        marker.pose.orientation.z = waypoints[GoalName][2]
        marker.pose.orientation.w = waypoints[GoalName][3]
        
        marker.scale.x, marker.scale.y, marker.scale.z = 1.0, 0.2, 0.1
        marker.color.r, marker.color.g, marker.color.b, marker.color.a = 1.0, 1.0, 1.0, 1.0
        
        self.Marker_Pub.publish(marker)
        rospy.loginfo("PublishMarker %s",GoalName)
        

if __name__ == '__main__':
    rospy.init_node('TopologyMap_server')
    server = TopologyMapAction(rospy.get_name())
    
    MarkerViewer = MarkerViewer()
    for i in waypoints:
        MarkerViewer.PublishMarker(i)
        rospy.sleep(0.2)
    rospy.spin()