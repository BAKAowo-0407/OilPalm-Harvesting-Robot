#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import rospy
import actionlib
from geometry_msgs.msg import PoseStamped
import forklift_server.msg

class RvizGoalTranslator:
    def __init__(self):
        rospy.init_node('rviz_goal_translator', anonymous=True)

        self.action_client = actionlib.SimpleActionClient('TopologyMap_server', forklift_server.msg.TopologyMapAction)
        rospy.loginfo("Waiting for TopologyMap_server...")
        self.action_client.wait_for_server()
        rospy.loginfo("Connected to TopologyMap_server.")

        # =========== 【 ✅ 關鍵修改 ✅ 】 ===========
        # 將訂閱的 Topic 從標準的 '/move_base_simple/goal'
        # 修改為您在 RViz Tool Properties 中設定的 'goal'
        self.rviz_subscriber = rospy.Subscriber('goal', PoseStamped, self.rviz_goal_callback, queue_size=1)
        # ==========================================
        
        rospy.loginfo("RViz Goal Translator is running and listening on topic 'goal'.")

    def rviz_goal_callback(self, msg):
        rospy.loginfo("Received a goal from RViz on topic 'goal'.")

        goal = forklift_server.msg.TopologyMapGoal()
        goal.target_pose = msg.pose

        rospy.loginfo("Translating and sending goal to TopologyMap_server...")
        self.action_client.send_goal(goal)

if __name__ == '__main__':
    try:
        translator = RvizGoalTranslator()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass