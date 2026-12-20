// // src/laser_scan_obstacle_detection.cpp
// // 最終安全修正版 (整合盲區偵測、動態安全距離、鎖定狀態機)

// #include <ros/ros.h>
// #include <sensor_msgs/LaserScan.h>
// #include <geometry_msgs/Twist.h>
// #include <algorithm> // C++ 標準函式庫，用於 std::max

// // === 全域變數 ===
// // 使用 'g_' 前綴來標示全域變數，是一種良好的程式設計習慣

// // 發布最終指令給機器人底盤的 Publisher
// ros::Publisher g_cmd_vel_robot_pub; 

// // 儲存從導航或鍵盤收到的最新期望速度
// geometry_msgs::Twist g_current_cmd_vel; 

// // 【核心】鎖定狀態旗標：如果為 true，則車輛被強制停止
// bool g_is_locked = false; 


// // === 回調函數：當收到 /cmd_vel 指令時執行 ===
// void cmdVelCallback(const geometry_msgs::Twist::ConstPtr& cmd_vel)
// {
//     // 無論何時都更新最新的期望速度
//     g_current_cmd_vel = *cmd_vel;
// }


// // === 回調函數：當收到雷射數據時執行 ===
// void scanCallback(const sensor_msgs::LaserScan::ConstPtr& scan)
// {
//     // --- 步驟 1: 尋找最近的有效障礙物距離 ---
//     float min_distance = std::numeric_limits<float>::infinity();
//     bool obstacle_detected = false;

//     for (size_t i = 0; i < scan->ranges.size(); ++i)
//     {
//         // 只考慮在感測器有效範圍內的讀數
//         if (scan->ranges[i] > scan->range_min && scan->ranges[i] < scan->range_max)
//         {
//             if (scan->ranges[i] < min_distance)
//             {
//                 min_distance = scan->ranges[i];
//                 obstacle_detected = true;
//             }
//         }
//     }

//     // 如果整個掃描範圍內都沒有有效的讀數（例如完全進入盲區）
//     if (!obstacle_detected)
//     {
//         // 為了安全，將距離設為0，強制觸發停車
//         min_distance = 0.0; 
//         ROS_WARN_THROTTLE(1.0, "No valid obstacle readings! Assuming immediate danger.");
//     }

//     // --- 步驟 2: 計算動態安全距離和解鎖距離 ---
    
//     // **可調參數**
//     const double MIN_BRAKING_BUFFER = 0.4;     // 最小剎車緩衝區 (公尺)
//     const double REACTION_TIME_FACTOR = 1.0;   // 反應時間係數 (秒)。速度越快，這個值會讓停止距離變得越長。
//     const double UNLOCK_SAFETY_BUFFER = 0.3;   // 解鎖安全邊際 (公尺)。製造一個遲滯區，防止抖動。

//     // 根據當前期望速度，計算出需要剎車的距離
//     double current_forward_speed = std::max(0.0, g_current_cmd_vel.linear.x);
//     double dynamic_stop_distance = MIN_BRAKING_BUFFER + current_forward_speed * REACTION_TIME_FACTOR;
    
//     // 計算必須要退到多遠才能「解鎖」
//     double unlock_distance = dynamic_stop_distance + UNLOCK_SAFETY_BUFFER;

//     // --- 步驟 3: 根據距離和鎖定狀態，做出決策 ---
    
//     // 檢查是否需要進入「鎖定」狀態
//     if (min_distance <= dynamic_stop_distance)
//     {
//         if (!g_is_locked) // 如果是剛從非鎖定變為鎖定，打印一次訊息
//         {
//             ROS_WARN("Obstacle detected at %.2f m (required > %.2f m). Locking vehicle!", min_distance, dynamic_stop_distance);
//         }
//         g_is_locked = true; // 進入或保持鎖定狀態
//     }
//     // 如果已經被鎖定，檢查是否滿足「解鎖」條件
//     else if (g_is_locked && min_distance > unlock_distance)
//     {
//         g_is_locked = false; // 解除鎖定
//         ROS_INFO("Obstacle cleared (%.2f m > %.2f m). Unlocking vehicle.", min_distance, unlock_distance);
//     }

//     // --- 步驟 4: 根據最終狀態，發布指令 ---
//     geometry_msgs::Twist final_cmd_vel;
//     if (g_is_locked)
//     {
//         // 只要是鎖定狀態，就無條件發送停止指令
//         final_cmd_vel.linear.x = 0.0;
//         final_cmd_vel.angular.z = 0.0;
//     }
//     else
//     {
//         // 非鎖定狀態，正常放行期望速度
//         final_cmd_vel = g_current_cmd_vel;
//     }

//     g_cmd_vel_robot_pub.publish(final_cmd_vel);
// }


// // === 主函數 ===
// int main(int argc, char** argv)
// {
//     ros::init(argc, argv, "laser_scan_obstacle_detection");
//     ros::NodeHandle nh;

//     // 訂閱過濾後的雷射數據，佇列大小設為 10 即可
//     ros::Subscriber scan_sub = nh.subscribe<sensor_msgs::LaserScan>("scan_filtered", 10, scanCallback);
    
//     // 訂閱導航或鍵盤發來的速度指令
//     ros::Subscriber cmd_vel_sub = nh.subscribe<geometry_msgs::Twist>("cmd_vel", 10, cmdVelCallback);
    
//     // 宣告要發佈給底盤的最終指令
//     g_cmd_vel_robot_pub = nh.advertise<geometry_msgs::Twist>("cmd_vel_robot", 10);

//     ROS_INFO("Laser Scan Obstacle Detection Node with safety lock is ready.");

//     ros::spin();
//     return 0;
// }


// src/laser_scan_obstacle_detection.cpp
#include <ros/ros.h>
#include <sensor_msgs/LaserScan.h>
#include <geometry_msgs/Twist.h>

ros::Publisher cmd_vel_robot_pub;
geometry_msgs::Twist current_cmd_vel;



// // from GPT 
// void scanCallback(const sensor_msgs::LaserScan::ConstPtr& scan)
// {
//     float min_distance = std::numeric_limits<float>::infinity();
//     bool obstacle_detected = false; // 新增一個旗標，標記是否偵測到有效障礙物

//     // 遍歷所有雷射點
//     for (size_t i = 0; i < scan->ranges.size(); ++i)
//     {
//         // **核心修正**：
//         // 1. 檢查讀數是否在感測器的有效範圍內 (scan->range_min, scan->range_max)
//         // 2. 檢查讀數是否比我們目前找到的最小值還小
//         if (scan->ranges[i] > scan->range_min && scan->ranges[i] < scan->range_max)
//         {
//             if (scan->ranges[i] < min_distance)
//             {
//                 min_distance = scan->ranges[i];
//                 obstacle_detected = true; // 既然找到了有效值，就設定旗標
//             }
//         }
//     }
    
//     // 如果 obstacle_detected 仍然是 false，代表所有點都是 inf, nan 或 0。
//     // 在這種情況下，我們無法判斷真實距離，為了安全起見，也應該視為有障礙物。
//     // 所以，我們主要根據 min_distance 的值來判斷。
//     // 如果沒有偵測到任何有效障礙物，min_distance 會保持為 infinity。
//     if (obstacle_detected)
//     {
//         ROS_INFO("Closest valid obstacle distance: %f", min_distance);
//     }
//     else
//     {
//         ROS_WARN("No valid obstacle distance detected! All ranges are inf, nan, or out of bounds. Assuming danger!");
//         // 如果沒有偵測到任何有效距離，將 min_distance 設為 0，強制觸發停車
//         min_distance = 0.0;
//     }


//     geometry_msgs::Twist cmd_vel_robot;
    
//     // 判斷邏輯保持不變，但現在 min_distance 的值更可靠了
//     if (min_distance <= 0.75)
//     {
//         // 停止
//         cmd_vel_robot.linear.x = 0.0;
//         cmd_vel_robot.linear.y = 0.0;
//         cmd_vel_robot.linear.z = 0.0;
//         cmd_vel_robot.angular.x = 0.0;
//         cmd_vel_robot.angular.y = 0.0;
//         cmd_vel_robot.angular.z = 0.0;
//     }
//     else
//     {
//         // 放行
//         cmd_vel_robot = current_cmd_vel;
//     }
//     cmd_vel_robot_pub.publish(cmd_vel_robot);
// }

// ori
void scanCallback(const sensor_msgs::LaserScan::ConstPtr& scan)
{
    float min_distance = std::numeric_limits<float>::infinity();
    // for (size_t i = 0; i < scan->ranges.size(); ++i)
    // {
    //     if (scan->ranges[i] < min_distance)
    //     {
    //         min_distance = scan->ranges[i];
    //     }
    // }



    for (size_t i = 0; i < scan->ranges.size(); ++i)
{
    // 1. 濾掉太近(雜訊)或太遠(無效)的數值
    if (scan->ranges[i] > scan->range_min && scan->ranges[i] < scan->range_max)
    {
        // 2. 找最小值
        if (scan->ranges[i] < min_distance)
        {
            min_distance = scan->ranges[i];
        }
    }
}


    ROS_INFO("Closest obstacle distance: %f", min_distance);

    geometry_msgs::Twist cmd_vel_robot;

    if (min_distance <= 0.65) // 0.7  
    // if (min_distance <= 0.57) // 0.7   
    // if (min_distance <= 0.6) // 0.7
    //if (min_distance <= 1.2) // 0.7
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

    ros::Subscriber scan_sub = nh.subscribe<sensor_msgs::LaserScan>("scan", 1000, scanCallback);
    // ros::Subscriber scan_sub = nh.subscribe<sensor_msgs::LaserScan>("laserscan", 1000, scanCallback);

    // ros::Subscriber scan_sub = nh.subscribe<sensor_msgs::LaserScan>("scan_filtered", 1000, scanCallback);
    ros::Subscriber cmd_vel_sub = nh.subscribe<geometry_msgs::Twist>("cmd_vel", 1000, cmdVelCallback);
    cmd_vel_robot_pub = nh.advertise<geometry_msgs::Twist>("cmd_vel_robot", 1000);

    ros::spin();
    return 0;
}

