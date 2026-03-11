#ifndef KITTI_PLAYER__KITTI_PLAYER_NODE_HPP_
#define KITTI_PLAYER__KITTI_PLAYER_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <std_msgs/msg/header.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <filesystem>
#include <string>
#include <vector>
#include <algorithm>

namespace kitti_player
{

/**
 * @brief Node that reads KITTI LiDAR .bin files and publishes them as PointCloud2 messages.
 * 
 * Supports both KITTI 3D Object Detection format (training/velodyne/*.bin)
 * and KITTI Raw Data format (date/drive/velodyne_points/data/*.bin).
 * 
 * Publishes at a configurable rate (default 10 Hz) to simulate real-time LiDAR.
 */
class KittiPlayerNode : public rclcpp::Node
{
public:
  explicit KittiPlayerNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  /// Timer callback that publishes the next frame
  void timer_callback();

  /// Load a single KITTI .bin file into a PCL point cloud
  /// @param filepath Path to the .bin file
  /// @return PCL point cloud with XYZI data
  pcl::PointCloud<pcl::PointXYZI>::Ptr load_bin_file(const std::string & filepath);

  /// Scan the data directory and collect all .bin file paths (sorted)
  void collect_bin_files();

  // ---- Publishers ----
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;

  // ---- Timer ----
  rclcpp::TimerBase::SharedPtr timer_;

  // ---- Parameters ----
  std::string data_dir_;        ///< Path to directory containing .bin files
  double playback_rate_;        ///< Hz (default 10.0)
  bool loop_;                   ///< Loop back to start after last frame (default true)
  std::string frame_id_;        ///< TF frame ID (default "velodyne")

  // ---- State ----
  std::vector<std::string> bin_files_;  ///< Sorted list of .bin file paths
  size_t current_index_;                ///< Index of next file to publish
  size_t total_frames_;                 ///< Total number of frames
};

}  // namespace kitti_player

#endif  // KITTI_PLAYER__KITTI_PLAYER_NODE_HPP_
