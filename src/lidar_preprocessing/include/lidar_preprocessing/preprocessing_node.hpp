#ifndef LIDAR_PREPROCESSING__PREPROCESSING_NODE_HPP_
#define LIDAR_PREPROCESSING__PREPROCESSING_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/filters/passthrough.h>
#include <pcl/filters/statistical_outlier_removal.h>

namespace lidar_preprocessing
{

/**
 * @brief Preprocessing node that filters raw LiDAR point clouds.
 * 
 * Pipeline:
 *   1. Passthrough filter — remove points outside region of interest
 *   2. Voxel grid downsample — reduce density while preserving shape
 *   3. Statistical outlier removal (optional) — remove noise
 * 
 * Subscribes: /kitti/points_raw (PointCloud2)
 * Publishes:  /lidar/preprocessed (PointCloud2)
 */
class PreprocessingNode : public rclcpp::Node
{
public:
  explicit PreprocessingNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  /// Callback for incoming point clouds
  void cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);

  /// Apply passthrough filter on a given axis
  void apply_passthrough(
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud,
    const std::string & axis, double min_val, double max_val);

  /// Apply voxel grid downsampling
  void apply_voxel_grid(
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud,
    float leaf_size);

  /// Apply statistical outlier removal
  void apply_outlier_removal(
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud,
    int mean_k, double stddev_thresh);

  // ---- Publishers & Subscribers ----
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_pub_;

  // ---- Parameters ----
  // Passthrough filter bounds (region of interest)
  double x_min_, x_max_;
  double y_min_, y_max_;
  double z_min_, z_max_;

  // Voxel grid
  float voxel_leaf_size_;

  // Statistical outlier removal
  bool use_outlier_removal_;
  int outlier_mean_k_;
  double outlier_stddev_;
};

}  // namespace lidar_preprocessing

#endif  // LIDAR_PREPROCESSING__PREPROCESSING_NODE_HPP_
