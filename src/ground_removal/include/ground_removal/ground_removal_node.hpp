#ifndef GROUND_REMOVAL__GROUND_REMOVAL_NODE_HPP_
#define GROUND_REMOVAL__GROUND_REMOVAL_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>

namespace ground_removal
{

/**
 * @brief Ground plane removal using RANSAC plane fitting.
 *
 * Segments the dominant plane (ground) from the point cloud and
 * publishes both ground and obstacle (non-ground) clouds separately.
 *
 * Subscribes: /lidar/preprocessed (PointCloud2)
 * Publishes:  /lidar/ground (PointCloud2)
 *             /lidar/obstacles (PointCloud2)
 */
class GroundRemovalNode : public rclcpp::Node
{
public:
  explicit GroundRemovalNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);

  // ---- Publishers & Subscribers ----
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr ground_pub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr obstacles_pub_;

  // ---- Parameters ----
  double distance_threshold_;   // RANSAC distance threshold (meters)
  int max_iterations_;          // RANSAC max iterations
  int ransac_iterations_;       // Number of iterative RANSAC passes
  double ground_z_max_;         // Max z value for a plane to be considered ground
};

}  // namespace ground_removal

#endif  // GROUND_REMOVAL__GROUND_REMOVAL_NODE_HPP_
