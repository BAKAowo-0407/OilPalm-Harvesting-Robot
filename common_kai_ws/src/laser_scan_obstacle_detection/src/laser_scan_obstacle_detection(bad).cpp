#include <ros/ros.h>
#include <sensor_msgs/LaserScan.h>
#include <geometry_msgs/Twist.h>
#include <cmath> // 用於 std::isinf, std::isnan

ros::Publisher cmd_vel_robot_pub;
geometry_msgs::Twist current_cmd_vel;

// ================= 參數設定區 =================
const float STOP_DISTANCE = 0.35;       // 停車距離
const float RESUME_DISTANCE = 0.40;     // 恢復距離
const float IGNORE_BODY_RADIUS = 0.20;  // 忽略車身半徑 (請確保這大於雷達中心到車殼的距離)
// ===========================================

bool is_emergency_stop = false;

void scanCallback(const sensor_msgs::LaserScan::ConstPtr& scan)
{
    float min_distance = std::numeric_limits<float>::infinity();

    // 1. 遍歷雷射數據
    for (size_t i = 0; i < scan->ranges.size(); ++i)
    {
        float range = scan->ranges[i];

        if (std::isinf(range) || std::isnan(range)) continue;
        if (range < IGNORE_BODY_RADIUS) continue; // 過濾車身

        if (range < min_distance)
        {
            min_distance = range;
        }
    }

    // 2. 決策邏輯
    // 為了除錯，我們希望看到具體數值，所以先把邏輯算完，最後再決定怎麼印
    bool previous_state = is_emergency_stop; // 紀錄上一刻的狀態

    if (min_distance <= STOP_DISTANCE)
    {
        is_emergency_stop = true;
    }
    else if (min_distance > RESUME_DISTANCE)
    {
        is_emergency_stop = false;
    }
    // (如果在 STOP 與 RESUME 中間，保持原狀態不變)


    // ==========================================================
    // 🔥【新增】即時監控顯示 (每 0.5 秒更新一次)
    // 這樣你就能一直看到數值在跳動，確認程式有在跑
    // ==========================================================
    if (is_emergency_stop)
    {
        // 危險狀態：用 WARN (黃字) 顯示
        ROS_WARN_THROTTLE(0.5, "[DANGER] STOPPED! Min Dist: %.3fm (Threshold: %.2fm)", min_distance, STOP_DISTANCE);
    }
    else
    {
        // 安全狀態：用 INFO (白字) 顯示
        ROS_INFO_THROTTLE(0.5, "[SAFE] Running... Min Dist: %.3fm", min_distance);
    }


    // 3. 發布指令
    geometry_msgs::Twist cmd_vel_robot;
    
    if (is_emergency_stop)
    {
        cmd_vel_robot.linear.x = 0.0;
        cmd_vel_robot.linear.y = 0.0;
        cmd_vel_robot.linear.z = 0.0;
        cmd_vel_robot.angular.x = 0.0;
        cmd_vel_robot.angular.y = 0.0;
        cmd_vel_robot.angular.z = 0.0;
    }
    else
    {
        cmd_vel_robot = current_cmd_vel;
    }

    cmd_vel_robot_pub.publish(cmd_vel_robot);
}

void cmdVelCallback(const geometry_msgs::Twist::ConstPtr& cmd_vel)
{
    current_cmd_vel = *cmd_vel;
}

int main(int argc, char** argv)
{
    ros::init(argc, argv, "laser_scan_obstacle_detection");
    ros::NodeHandle nh;

    // 訂閱 scan
    ros::Subscriber scan_sub = nh.subscribe<sensor_msgs::LaserScan>("scan", 100, scanCallback);
    
    // 訂閱 cmd_vel
    ros::Subscriber cmd_vel_sub = nh.subscribe<geometry_msgs::Twist>("cmd_vel", 100, cmdVelCallback);
    
    // 發布 cmd_vel_robot
    cmd_vel_robot_pub = nh.advertise<geometry_msgs::Twist>("cmd_vel_robot", 100);

    ROS_INFO("=== Safety Node Started ===");
    ROS_INFO("Monitoring Topic: /scan");
    ROS_INFO("Stop Distance: %.2fm", STOP_DISTANCE);

    ros::spin();
    return 0;
}