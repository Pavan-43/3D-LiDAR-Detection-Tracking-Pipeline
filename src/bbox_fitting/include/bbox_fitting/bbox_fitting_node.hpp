#ifndef BBOX_FITTING__BBOX_FITTING_NODE_HPP_
#define BBOX_FITTING__BBOX_FITTING_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>
#include <pcl/common/common.h>
#include <pcl/common/centroid.h>
#include <pcl/common/pca.h>

#include <vector>
#include <Eigen/Dense>

namespace bbox_fitting
{

/// Represents a single oriented 3D bounding box
struct OrientedBBox
{
  Eigen::Vector3f center;       // Center position (x, y, z)
  Eigen::Vector3f dimensions;   // Width, length, height
  float yaw;                    // Rotation around z-axis (radians)
  size_t num_points;            // Number of points in this cluster
  int cluster_id;               // Cluster index from this frame
};

/**
 * @brief Fits oriented 3D bounding boxes to clustered point clouds using PCA.
 *
 * Takes the colored cluster cloud from the clustering node, separates it
 * back into individual clusters by color, and fits PCA-based oriented
 * bounding boxes to each cluster.
 *
 * Subscribes: /lidar/obstacles (PointCloud2)
 *             /lidar/cluster_markers (MarkerArray) — to get cluster info
 * Publishes:  /lidar/bboxes (MarkerArray — oriented bounding boxes)
 *             /lidar/bbox_centroids (MarkerArray — centroid spheres for tracker)
 */
class BBoxFittingNode : public rclcpp::Node
{
public:
  explicit BBoxFittingNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg);

  /// Fit an oriented bounding box to a cluster using PCA
  OrientedBBox fit_oriented_bbox(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr & cluster, int cluster_id);

  /// Separate a colored (XYZRGB) cloud back into individual clusters
  std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> separate_clusters(
    const pcl::PointCloud<pcl::PointXYZRGB>::Ptr & colored_cloud);

  /// Create visualization markers for oriented bounding boxes
  visualization_msgs::msg::MarkerArray create_bbox_markers(
    const std::vector<OrientedBBox> & bboxes,
    const std_msgs::msg::Header & header);

  // ---- Publishers & Subscribers ----
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr bbox_pub_;

  // Store latest bboxes for the tracker to access
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr centroid_pub_;

  int prev_marker_count_;

  // ---- Parameters ----
  double min_points_for_pca_;   // Min points to attempt PCA fitting
};

}  // namespace bbox_fitting

#endif  // BBOX_FITTING__BBOX_FITTING_NODE_HPP_
