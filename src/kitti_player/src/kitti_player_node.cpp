#include "kitti_player/kitti_player_node.hpp"

#include <fstream>
#include <chrono>

namespace kitti_player
{

KittiPlayerNode::KittiPlayerNode(const rclcpp::NodeOptions & options)
: Node("kitti_player", options),
  current_index_(0),
  total_frames_(0)
{
  // ---- Declare parameters ----
  this->declare_parameter<std::string>("data_dir", "");
  this->declare_parameter<double>("playback_rate", 10.0);
  this->declare_parameter<bool>("loop", true);
  this->declare_parameter<std::string>("frame_id", "velodyne");

  // ---- Get parameters ----
  data_dir_ = this->get_parameter("data_dir").as_string();
  playback_rate_ = this->get_parameter("playback_rate").as_double();
  loop_ = this->get_parameter("loop").as_bool();
  frame_id_ = this->get_parameter("frame_id").as_string();

  // ---- Validate data directory ----
  if (data_dir_.empty()) {
    RCLCPP_ERROR(this->get_logger(),
      "Parameter 'data_dir' is empty! Set it to your KITTI velodyne directory.");
    RCLCPP_ERROR(this->get_logger(),
      "Example: --ros-args -p data_dir:=/home/pavan/lidar_pipeline_ws/data/kitti/raw/.../velodyne_points/data");
    rclcpp::shutdown();
    return;
  }

  if (!std::filesystem::exists(data_dir_)) {
    RCLCPP_ERROR(this->get_logger(), "Data directory does not exist: %s", data_dir_.c_str());
    rclcpp::shutdown();
    return;
  }

  // ---- Collect .bin files ----
  collect_bin_files();

  if (bin_files_.empty()) {
    RCLCPP_ERROR(this->get_logger(), "No .bin files found in: %s", data_dir_.c_str());
    rclcpp::shutdown();
    return;
  }

  total_frames_ = bin_files_.size();
  RCLCPP_INFO(this->get_logger(), "Found %zu LiDAR frames in: %s", total_frames_, data_dir_.c_str());
  RCLCPP_INFO(this->get_logger(), "Playback rate: %.1f Hz | Loop: %s | Frame ID: %s",
    playback_rate_, loop_ ? "true" : "false", frame_id_.c_str());

  // ---- Create publisher ----
  cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "/kitti/points_raw", rclcpp::QoS(10));

  // ---- Create timer ----
  auto period = std::chrono::duration<double>(1.0 / playback_rate_);
  timer_ = this->create_wall_timer(
    std::chrono::duration_cast<std::chrono::nanoseconds>(period),
    std::bind(&KittiPlayerNode::timer_callback, this));

  RCLCPP_INFO(this->get_logger(), "KITTI Player started. Publishing on /kitti/points_raw");
}

void KittiPlayerNode::collect_bin_files()
{
  bin_files_.clear();

  for (const auto & entry : std::filesystem::directory_iterator(data_dir_)) {
    if (entry.path().extension() == ".bin") {
      bin_files_.push_back(entry.path().string());
    }
  }

  // Sort alphabetically (KITTI files are numbered: 000000.bin, 000001.bin, ...)
  std::sort(bin_files_.begin(), bin_files_.end());
}

pcl::PointCloud<pcl::PointXYZI>::Ptr KittiPlayerNode::load_bin_file(const std::string & filepath)
{
  auto cloud = std::make_shared<pcl::PointCloud<pcl::PointXYZI>>();

  // Open file in binary mode
  std::ifstream file(filepath, std::ios::binary);
  if (!file.is_open()) {
    RCLCPP_ERROR(this->get_logger(), "Failed to open: %s", filepath.c_str());
    return cloud;
  }

  // Get file size to calculate number of points
  file.seekg(0, std::ios::end);
  size_t file_size = file.tellg();
  file.seekg(0, std::ios::beg);

  // Each point = 4 floats (x, y, z, intensity) = 16 bytes
  size_t num_points = file_size / (4 * sizeof(float));
  cloud->points.resize(num_points);

  // Read all points at once
  // KITTI binary format: x y z intensity (4 floats per point, little-endian)
  for (size_t i = 0; i < num_points; ++i) {
    float point[4];
    file.read(reinterpret_cast<char *>(point), 4 * sizeof(float));

    cloud->points[i].x = point[0];
    cloud->points[i].y = point[1];
    cloud->points[i].z = point[2];
    cloud->points[i].intensity = point[3];
  }

  cloud->width = num_points;
  cloud->height = 1;  // Unorganized point cloud
  cloud->is_dense = true;

  file.close();
  return cloud;
}

void KittiPlayerNode::timer_callback()
{
  if (current_index_ >= total_frames_) {
    if (loop_) {
      RCLCPP_INFO(this->get_logger(), "Reached end of sequence. Looping back to start.");
      current_index_ = 0;
    } else {
      RCLCPP_INFO(this->get_logger(), "Reached end of sequence. Stopping playback.");
      timer_->cancel();
      return;
    }
  }

  // Load the current .bin file
  auto start_time = std::chrono::high_resolution_clock::now();
  auto cloud = load_bin_file(bin_files_[current_index_]);
  auto load_time = std::chrono::high_resolution_clock::now();

  // Convert PCL cloud to ROS2 PointCloud2 message
  sensor_msgs::msg::PointCloud2 cloud_msg;
  pcl::toROSMsg(*cloud, cloud_msg);

  // Set header
  cloud_msg.header.stamp = this->get_clock()->now();
  cloud_msg.header.frame_id = frame_id_;

  // Publish
  cloud_pub_->publish(cloud_msg);

  // Log timing info
  auto duration_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
    load_time - start_time).count();

  RCLCPP_DEBUG(this->get_logger(),
    "Frame %zu/%zu | Points: %zu | Load time: %ld ms | File: %s",
    current_index_ + 1, total_frames_, cloud->points.size(), duration_ms,
    std::filesystem::path(bin_files_[current_index_]).filename().c_str());

  current_index_++;
}

}  // namespace kitti_player
