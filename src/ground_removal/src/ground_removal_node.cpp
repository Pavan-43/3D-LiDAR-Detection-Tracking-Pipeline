#include "ground_removal/ground_removal_node.hpp"
#include <chrono>

namespace ground_removal
{

GroundRemovalNode::GroundRemovalNode(const rclcpp::NodeOptions & options)
: Node("ground_removal", options)
{
  // ---- Declare parameters ----
  this->declare_parameter<double>("distance_threshold", 0.2);
  this->declare_parameter<int>("max_iterations", 200);
  this->declare_parameter<int>("ransac_iterations", 2);
  this->declare_parameter<double>("ground_z_max", 0.5);

  // ---- Get parameters ----
  distance_threshold_ = this->get_parameter("distance_threshold").as_double();
  max_iterations_ = this->get_parameter("max_iterations").as_int();
  ransac_iterations_ = this->get_parameter("ransac_iterations").as_int();
  ground_z_max_ = this->get_parameter("ground_z_max").as_double();

  RCLCPP_INFO(this->get_logger(), "Ground Removal configuration:");
  RCLCPP_INFO(this->get_logger(), "  RANSAC distance threshold: %.3f m", distance_threshold_);
  RCLCPP_INFO(this->get_logger(), "  RANSAC max iterations: %d", max_iterations_);
  RCLCPP_INFO(this->get_logger(), "  Iterative passes: %d", ransac_iterations_);
  RCLCPP_INFO(this->get_logger(), "  Ground z max: %.2f m", ground_z_max_);

  // ---- Create subscriber & publishers ----
  cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
    "/lidar/preprocessed", rclcpp::QoS(10),
    std::bind(&GroundRemovalNode::cloud_callback, this, std::placeholders::_1));

  ground_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "/lidar/ground", rclcpp::QoS(10));

  obstacles_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "/lidar/obstacles", rclcpp::QoS(10));

  RCLCPP_INFO(this->get_logger(), "Ground removal node ready. Listening on /lidar/preprocessed");
}

void GroundRemovalNode::cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  auto start = std::chrono::high_resolution_clock::now();

  // Convert ROS2 message to PCL
  pcl::PointCloud<pcl::PointXYZI>::Ptr input_cloud(new pcl::PointCloud<pcl::PointXYZI>);
  pcl::fromROSMsg(*msg, *input_cloud);

  if (input_cloud->points.empty()) {
    RCLCPP_WARN(this->get_logger(), "Received empty point cloud");
    return;
  }

  // Accumulate all ground points across iterative RANSAC passes
  pcl::PointCloud<pcl::PointXYZI>::Ptr all_ground(new pcl::PointCloud<pcl::PointXYZI>);
  pcl::PointCloud<pcl::PointXYZI>::Ptr remaining(new pcl::PointCloud<pcl::PointXYZI>);
  *remaining = *input_cloud;

  size_t original_size = input_cloud->points.size();

  // ---- Iterative RANSAC ground removal ----
  // Multiple passes catch ground on slopes and uneven terrain
  for (int iter = 0; iter < ransac_iterations_; ++iter) {
    if (remaining->points.size() < 100) {
      break;  // Too few points left to fit a plane
    }

    // Set up RANSAC plane segmentation
    pcl::SACSegmentation<pcl::PointXYZI> seg;
    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setDistanceThreshold(distance_threshold_);
    seg.setMaxIterations(max_iterations_);
    seg.setInputCloud(remaining);

    pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);

    // Perform segmentation
    seg.segment(*inliers, *coefficients);

    if (inliers->indices.empty()) {
      RCLCPP_DEBUG(this->get_logger(), "RANSAC pass %d: no plane found", iter + 1);
      break;
    }

    // Check if the detected plane is roughly horizontal (ground)
    // A ground plane has a normal vector close to [0, 0, 1]
    // coefficients: ax + by + cz + d = 0
    double nx = coefficients->values[0];
    double ny = coefficients->values[1];
    double nz = coefficients->values[2];

    // The plane normal's z-component should be dominant for a ground plane
    // abs(nz) > 0.7 means the plane is within ~45 degrees of horizontal
    if (std::abs(nz) < 0.7) {
      RCLCPP_DEBUG(this->get_logger(),
        "RANSAC pass %d: plane rejected (not horizontal, nz=%.2f)", iter + 1, nz);
      break;
    }

    // Also check: the average z of inlier points should be below ground_z_max_
    double z_sum = 0.0;
    for (const auto & idx : inliers->indices) {
      z_sum += remaining->points[idx].z;
    }
    double avg_z = z_sum / inliers->indices.size();

    if (avg_z > ground_z_max_) {
      RCLCPP_DEBUG(this->get_logger(),
        "RANSAC pass %d: plane rejected (avg z=%.2f > %.2f)", iter + 1, avg_z, ground_z_max_);
      break;
    }

    // Extract ground (inliers) and non-ground (outliers)
    pcl::ExtractIndices<pcl::PointXYZI> extract;
    extract.setInputCloud(remaining);
    extract.setIndices(inliers);

    // Get ground points from this pass
    pcl::PointCloud<pcl::PointXYZI>::Ptr ground_pass(new pcl::PointCloud<pcl::PointXYZI>);
    extract.setNegative(false);
    extract.filter(*ground_pass);
    *all_ground += *ground_pass;  // Accumulate ground points

    // Keep non-ground for next iteration
    pcl::PointCloud<pcl::PointXYZI>::Ptr non_ground(new pcl::PointCloud<pcl::PointXYZI>);
    extract.setNegative(true);
    extract.filter(*non_ground);
    *remaining = *non_ground;

    RCLCPP_DEBUG(this->get_logger(),
      "RANSAC pass %d: removed %zu ground points (nz=%.2f, avg_z=%.2f)",
      iter + 1, ground_pass->points.size(), nz, avg_z);
  }

  // ---- Publish ground cloud ----
  sensor_msgs::msg::PointCloud2 ground_msg;
  pcl::toROSMsg(*all_ground, ground_msg);
  ground_msg.header = msg->header;
  ground_pub_->publish(ground_msg);

  // ---- Publish obstacle cloud ----
  sensor_msgs::msg::PointCloud2 obstacles_msg;
  pcl::toROSMsg(*remaining, obstacles_msg);
  obstacles_msg.header = msg->header;
  obstacles_pub_->publish(obstacles_msg);

  auto end = std::chrono::high_resolution_clock::now();
  auto duration_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

  RCLCPP_DEBUG(this->get_logger(),
    "Ground removal: %zu total → %zu ground + %zu obstacles | %.1f ms",
    original_size, all_ground->points.size(), remaining->points.size(), duration_ms);
}

}  // namespace ground_removal
