#!/usr/bin/env python3

# import rospy
# import numpy as np
# from sensor_msgs.msg import PointCloud2
# from leg_tracker.msg import PersonArray

# class HumanCloudFilter:
#     def __init__(self):
#         rospy.init_node('human_cloud_filter_node')
        
#         # 設定過濾半徑 (預設 0.6 公尺，即直徑 1.2 公尺的圓柱體)
#         self.filter_radius = rospy.get_param('~filter_radius', 0.6)
#         self.radius_sq = self.filter_radius ** 2
#         self.people_positions = []
        
#         # 訂閱 Tracker 算出來的行人座標
#         rospy.Subscriber('/people_tracked', PersonArray, self.people_cb)
#         # 訂閱原始 3D 光達點雲
#         rospy.Subscriber('/velodyne_points', PointCloud2, self.cloud_cb, queue_size=1)
        
#         # 發布乾淨的 3D 點雲給 LIO-SAM
#         self.pub_cloud = rospy.Publisher('/points_filtered', PointCloud2, queue_size=1)
        
#         rospy.loginfo("3D PointCloud Filter for LIO-SAM is running. Radius: %.2fm", self.filter_radius)

#     def people_cb(self, msg):
#         # 更新目前所有行人的 (x, y) 座標
#         positions = []
#         for person in msg.people:
#             positions.append([person.pose.position.x, person.pose.position.y])
#         self.people_positions = np.array(positions)

#     def cloud_cb(self, msg):
#         # 1. 確保 frame_id 一致
#         target_frame = msg.header.frame_id
        
#         if len(self.people_positions) == 0:
#             self.pub_cloud.publish(msg)
#             return

#         num_points = msg.width * msg.height
#         raw_data = np.frombuffer(msg.data, dtype=np.uint8).reshape(num_points, msg.point_step)
        
#         x_offset = next((f.offset for f in msg.fields if f.name == 'x'), 0)
#         y_offset = next((f.offset for f in msg.fields if f.name == 'y'), 4)
        
#         x_data = raw_data[:, x_offset:x_offset+4].copy().view(np.float32).flatten()
#         y_data = raw_data[:, y_offset:y_offset+4].copy().view(np.float32).flatten()
        
#         pts = np.vstack((x_data, y_data)).T 
#         keep_mask = np.ones(num_points, dtype=bool)
        
#         for person in self.people_positions:
#             dist_sq = (pts[:, 0] - person[0])**2 + (pts[:, 1] - person[1])**2
#             keep_mask &= (dist_sq > self.radius_sq)
            
#         filtered_raw_data = raw_data[keep_mask]
        
#         # 2. 建立新訊息，但必須完整保留原始 header (包含 stamp 和 frame_id)
#         new_msg = PointCloud2()
#         new_msg.header.stamp = msg.header.stamp
#         new_msg.header.frame_id = target_frame # 強制設定與輸入點雲相同的 frame_id
        
#         new_msg.height = 1
#         new_msg.width = len(filtered_raw_data)
#         new_msg.fields = msg.fields
#         new_msg.is_bigendian = msg.is_bigendian
#         new_msg.point_step = msg.point_step
#         new_msg.row_step = msg.point_step * new_msg.width
#         new_msg.is_dense = True 
#         new_msg.data = filtered_raw_data.tobytes()
        
#         self.pub_cloud.publish(new_msg)

# if __name__ == '__main__':
#     try:
#         HumanCloudFilter()
#         rospy.spin()
#     except rospy.ROSInterruptException:
#         pass




import rospy
import numpy as np
from sensor_msgs.msg import PointCloud2
from leg_tracker.msg import PersonArray

class HumanCloudFilter:
    def __init__(self):
        rospy.init_node('human_cloud_filter_node')
        
        # 設定過濾半徑 (預設 0.6 公尺，即直徑 1.2 公尺的圓柱體)
        self.filter_radius = rospy.get_param('~filter_radius', 0.6)
        self.radius_sq = self.filter_radius ** 2
        self.people_positions = []
        
        # 訂閱 Tracker 算出來的行人座標
        rospy.Subscriber('/people_tracked', PersonArray, self.people_cb)
        # 訂閱原始 3D 光達點雲
        rospy.Subscriber('/velodyne_points', PointCloud2, self.cloud_cb, queue_size=1)
        
        # 1. 發布乾淨的 3D 點雲給 LIO-SAM
        self.pub_cloud = rospy.Publisher('/points_filtered', PointCloud2, queue_size=1)
        
        # 2. 新增：發布被挖掉的「純行人點雲」給 RViz 顯示
        self.pub_human_cloud = rospy.Publisher('/points_humans_only', PointCloud2, queue_size=1)
        
        rospy.loginfo("3D PointCloud Filter for LIO-SAM is running. Radius: %.2fm", self.filter_radius)

    def people_cb(self, msg):
        # 更新目前所有行人的 (x, y) 座標
        positions = []
        for person in msg.people:
            positions.append([person.pose.position.x, person.pose.position.y])
        self.people_positions = np.array(positions)

    def cloud_cb(self, msg):
        target_frame = msg.header.frame_id
        
        # 如果當前畫面上沒有行人，發布原始點雲給 LIO-SAM，並發布空點雲給行人 Topic
        if len(self.people_positions) == 0:
            self.pub_cloud.publish(msg)
            
            # 建立空點雲發布，避免 RViz 畫面殘留
            empty_msg = PointCloud2()
            empty_msg.header = msg.header
            empty_msg.fields = msg.fields
            empty_msg.point_step = msg.point_step
            empty_msg.is_dense = True
            self.pub_human_cloud.publish(empty_msg)
            return

        num_points = msg.width * msg.height
        raw_data = np.frombuffer(msg.data, dtype=np.uint8).reshape(num_points, msg.point_step)
        
        x_offset = next((f.offset for f in msg.fields if f.name == 'x'), 0)
        y_offset = next((f.offset for f in msg.fields if f.name == 'y'), 4)
        
        x_data = raw_data[:, x_offset:x_offset+4].copy().view(np.float32).flatten()
        y_data = raw_data[:, y_offset:y_offset+4].copy().view(np.float32).flatten()
        
        pts = np.vstack((x_data, y_data)).T 
        keep_mask = np.ones(num_points, dtype=bool)
        
        for person in self.people_positions:
            dist_sq = (pts[:, 0] - person[0])**2 + (pts[:, 1] - person[1])**2
            keep_mask &= (dist_sq > self.radius_sq)
            
        # 區分兩組點雲
        filtered_raw_data = raw_data[keep_mask]       # 給 LIO-SAM 的背景（靜態環境）
        human_raw_data = raw_data[~keep_mask]        # 被挖掉的行人點雲（動態障礙物）
        
        # ================= 發布背景點雲給 LIO-SAM =================
        new_msg = PointCloud2()
        new_msg.header.stamp = msg.header.stamp
        new_msg.header.frame_id = target_frame
        new_msg.height = 1
        new_msg.width = len(filtered_raw_data)
        new_msg.fields = msg.fields
        new_msg.is_bigendian = msg.is_bigendian
        new_msg.point_step = msg.point_step
        new_msg.row_step = msg.point_step * new_msg.width
        new_msg.is_dense = True 
        new_msg.data = filtered_raw_data.tobytes()
        self.pub_cloud.publish(new_msg)

        # ================= 新增：發布行人點雲給 RViz =================
        human_msg = PointCloud2()
        human_msg.header.stamp = msg.header.stamp
        human_msg.header.frame_id = target_frame
        human_msg.height = 1
        human_msg.width = len(human_raw_data)
        human_msg.fields = msg.fields
        human_msg.is_bigendian = msg.is_bigendian
        human_msg.point_step = msg.point_step
        human_msg.row_step = msg.point_step * human_msg.width
        human_msg.is_dense = True 
        human_msg.data = human_raw_data.tobytes()
        self.pub_human_cloud.publish(human_msg)

if __name__ == '__main__':
    try:
        HumanCloudFilter()
        rospy.spin()
    except rospy.ROSInterruptException:
        pass