#ifndef OBJECT_CLUSTERING__CLUSTERING_NODE_HPP_
#define OBJECT_CLUSTERING__CLUSTERING_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>
#include <geometry_msgs/msg/point.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/search/kdtree.h>
#include <pcl/common/common.h>
#include <pcl/common/centroid.h>

#include <vector>

namespace object_clustering
{

/**
 * @brief Euclidean clustering of obstacle points into individual objects.
 *
 * Uses KD-tree based nearest neighbor search to group nearby points
 * into clusters, then validates clusters by physical size.
 *
 * Subscribes: /lidar/obstacles (PointCloud2)
 * Publishes:  /lidar/clusters (PointCloud2 — colored by cluster)
 *             /lidar/cluster_markers (MarkerArray — bounding boxes)
 */
class ClusteringNode : public rclcpp::Node
{
public:
  explicit ClusteringNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);

  /// Create colored point cloud where each cluster has a unique color
  sensor_msgs::msg::PointCloud2 create_colored_cloud(
    const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> & clusters,
    const std_msgs::msg::Header & header);

  /// Create marker array with bounding boxes for each cluster
  visualization_msgs::msg::MarkerArray create_cluster_markers(
    const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> & clusters,
    const std_msgs::msg::Header & header);

  // ---- Publishers & Subscribers ----
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr clusters_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr markers_pub_;

  // ---- Parameters ----
  double cluster_tolerance_;    // Max distance between points in same cluster (meters)
  int min_cluster_size_;        // Min points per cluster
  int max_cluster_size_;        // Max points per cluster
  double min_box_size_;         // Min dimension of bounding box (meters)
  double max_box_size_;         // Max dimension of bounding box (meters)

  // Track previous marker count for cleanup
  int prev_marker_count_;
};

}  // namespace object_clustering

#endif  // OBJECT_CLUSTERING__CLUSTERING_NODE_HPP_
