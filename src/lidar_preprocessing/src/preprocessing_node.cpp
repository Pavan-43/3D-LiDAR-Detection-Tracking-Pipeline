#include "lidar_preprocessing/preprocessing_node.hpp"

#include <chrono>

namespace lidar_preprocessing
{

PreprocessingNode::PreprocessingNode(const rclcpp::NodeOptions & options)
: Node("lidar_preprocessing", options)
{
  // ---- Declare parameters with defaults ----
  // Passthrough filter: Region of interest for KITTI data
  // x: forward (0 to 70m — we only care about what's ahead)
  // y: lateral (-40 to 40m — full road width)
  // z: height (-2 to 1m — ground to slightly above vehicles)
  this->declare_parameter<double>("x_min", 0.0);
  this->declare_parameter<double>("x_max", 70.0);
  this->declare_parameter<double>("y_min", -40.0);
  this->declare_parameter<double>("y_max", 40.0);
  this->declare_parameter<double>("z_min", -2.0);
  this->declare_parameter<double>("z_max", 1.0);

  // Voxel grid: leaf size in meters (0.1 = 10cm resolution)
  this->declare_parameter<double>("voxel_leaf_size", 0.1);

  // Statistical outlier removal
  this->declare_parameter<bool>("use_outlier_removal", false);
  this->declare_parameter<int>("outlier_mean_k", 50);
  this->declare_parameter<double>("outlier_stddev", 1.0);

  // ---- Get parameters ----
  x_min_ = this->get_parameter("x_min").as_double();
  x_max_ = this->get_parameter("x_max").as_double();
  y_min_ = this->get_parameter("y_min").as_double();
  y_max_ = this->get_parameter("y_max").as_double();
  z_min_ = this->get_parameter("z_min").as_double();
  z_max_ = this->get_parameter("z_max").as_double();
  voxel_leaf_size_ = static_cast<float>(this->get_parameter("voxel_leaf_size").as_double());
  use_outlier_removal_ = this->get_parameter("use_outlier_removal").as_bool();
  outlier_mean_k_ = this->get_parameter("outlier_mean_k").as_int();
  outlier_stddev_ = this->get_parameter("outlier_stddev").as_double();

  // ---- Log configuration ----
  RCLCPP_INFO(this->get_logger(), "Preprocessing configuration:");
  RCLCPP_INFO(this->get_logger(), "  ROI: x[%.1f, %.1f] y[%.1f, %.1f] z[%.1f, %.1f]",
    x_min_, x_max_, y_min_, y_max_, z_min_, z_max_);
  RCLCPP_INFO(this->get_logger(), "  Voxel leaf size: %.3f m", voxel_leaf_size_);
  RCLCPP_INFO(this->get_logger(), "  Outlier removal: %s", use_outlier_removal_ ? "ON" : "OFF");

  // ---- Create subscriber & publisher ----
  cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
    "/kitti/points_raw", rclcpp::QoS(10),
    std::bind(&PreprocessingNode::cloud_callback, this, std::placeholders::_1));

  cloud_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "/lidar/preprocessed", rclcpp::QoS(10));

  RCLCPP_INFO(this->get_logger(), "Preprocessing node ready. Listening on /kitti/points_raw");
}

void PreprocessingNode::cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  auto start = std::chrono::high_resolution_clock::now();

  // Convert ROS2 message to PCL point cloud
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
  pcl::fromROSMsg(*msg, *cloud);

  size_t original_size = cloud->points.size();

  // ---- Step 1: Passthrough filters (Region of Interest) ----
  apply_passthrough(cloud, "x", x_min_, x_max_);
  apply_passthrough(cloud, "y", y_min_, y_max_);
  apply_passthrough(cloud, "z", z_min_, z_max_);

  size_t after_passthrough = cloud->points.size();

  // ---- Step 2: Voxel grid downsampling ----
  apply_voxel_grid(cloud, voxel_leaf_size_);

  size_t after_voxel = cloud->points.size();

  // ---- Step 3: Statistical outlier removal (optional) ----
  if (use_outlier_removal_) {
    apply_outlier_removal(cloud, outlier_mean_k_, outlier_stddev_);
  }

  size_t final_size = cloud->points.size();

  // Convert back to ROS2 message
  sensor_msgs::msg::PointCloud2 output_msg;
  pcl::toROSMsg(*cloud, output_msg);
  output_msg.header = msg->header;  // Preserve original header (timestamp + frame_id)

  cloud_pub_->publish(output_msg);

  // Log timing and reduction stats
  auto end = std::chrono::high_resolution_clock::now();
  auto duration_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

  RCLCPP_DEBUG(this->get_logger(),
    "Preprocessing: %zu → %zu → %zu → %zu points (%.1f%% reduction) | %.1f ms",
    original_size, after_passthrough, after_voxel, final_size,
    (1.0 - static_cast<double>(final_size) / original_size) * 100.0,
    duration_ms);
}

void PreprocessingNode::apply_passthrough(
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud,
  const std::string & axis, double min_val, double max_val)
{
  pcl::PassThrough<pcl::PointXYZI> filter;
  filter.setInputCloud(cloud);
  filter.setFilterFieldName(axis);
  filter.setFilterLimits(min_val, max_val);
  filter.filter(*cloud);  // Filter in-place
}

void PreprocessingNode::apply_voxel_grid(
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud,
  float leaf_size)
{
  pcl::VoxelGrid<pcl::PointXYZI> filter;
  filter.setInputCloud(cloud);
  filter.setLeafSize(leaf_size, leaf_size, leaf_size);
  filter.filter(*cloud);
}

void PreprocessingNode::apply_outlier_removal(
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud,
  int mean_k, double stddev_thresh)
{
  pcl::StatisticalOutlierRemoval<pcl::PointXYZI> filter;
  filter.setInputCloud(cloud);
  filter.setMeanK(mean_k);
  filter.setStddevMulThresh(stddev_thresh);
  filter.filter(*cloud);
}

}  // namespace lidar_preprocessing
