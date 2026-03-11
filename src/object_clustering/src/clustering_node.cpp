#include "object_clustering/clustering_node.hpp"
#include <chrono>
#include <cmath>

namespace object_clustering
{

// Predefined colors for clusters (RGB, 0-1 range)
static const std::vector<std::array<float, 3>> COLORS = {
  {1.0f, 0.0f, 0.0f},   // Red
  {0.0f, 0.0f, 1.0f},   // Blue
  {1.0f, 1.0f, 0.0f},   // Yellow
  {1.0f, 0.0f, 1.0f},   // Magenta
  {0.0f, 1.0f, 1.0f},   // Cyan
  {1.0f, 0.5f, 0.0f},   // Orange
  {0.5f, 0.0f, 1.0f},   // Purple
  {0.0f, 1.0f, 0.5f},   // Spring green
  {1.0f, 0.0f, 0.5f},   // Rose
  {0.5f, 1.0f, 0.0f},   // Lime
  {0.0f, 0.5f, 1.0f},   // Sky blue
  {1.0f, 0.5f, 0.5f},   // Salmon
};

ClusteringNode::ClusteringNode(const rclcpp::NodeOptions & options)
: Node("object_clustering", options),
  prev_marker_count_(0)
{
  // ---- Declare parameters ----
  this->declare_parameter<double>("cluster_tolerance", 0.5);
  this->declare_parameter<int>("min_cluster_size", 20);
  this->declare_parameter<int>("max_cluster_size", 25000);
  this->declare_parameter<double>("min_box_size", 0.2);
  this->declare_parameter<double>("max_box_size", 15.0);

  // ---- Get parameters ----
  cluster_tolerance_ = this->get_parameter("cluster_tolerance").as_double();
  min_cluster_size_ = this->get_parameter("min_cluster_size").as_int();
  max_cluster_size_ = this->get_parameter("max_cluster_size").as_int();
  min_box_size_ = this->get_parameter("min_box_size").as_double();
  max_box_size_ = this->get_parameter("max_box_size").as_double();

  RCLCPP_INFO(this->get_logger(), "Clustering configuration:");
  RCLCPP_INFO(this->get_logger(), "  Cluster tolerance: %.2f m", cluster_tolerance_);
  RCLCPP_INFO(this->get_logger(), "  Cluster size: [%d, %d] points", min_cluster_size_, max_cluster_size_);
  RCLCPP_INFO(this->get_logger(), "  Box size: [%.1f, %.1f] m", min_box_size_, max_box_size_);

  // ---- Create subscriber & publishers ----
  cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
    "/lidar/obstacles", rclcpp::QoS(10),
    std::bind(&ClusteringNode::cloud_callback, this, std::placeholders::_1));

  clusters_pub_ = this->create_publisher<sensor_msgs::msg::PointCloud2>(
    "/lidar/clusters", rclcpp::QoS(10));

  markers_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
    "/lidar/cluster_markers", 10);

  RCLCPP_INFO(this->get_logger(), "Clustering node ready. Listening on /lidar/obstacles");
}

void ClusteringNode::cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  auto start = std::chrono::high_resolution_clock::now();

  // Convert to PCL
  pcl::PointCloud<pcl::PointXYZI>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZI>);
  pcl::fromROSMsg(*msg, *cloud);

  if (cloud->points.empty()) {
    return;
  }

  // ---- Build KD-tree for efficient nearest-neighbor search ----
  pcl::search::KdTree<pcl::PointXYZI>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZI>);
  tree->setInputCloud(cloud);

  // ---- Euclidean cluster extraction ----
  std::vector<pcl::PointIndices> cluster_indices;
  pcl::EuclideanClusterExtraction<pcl::PointXYZI> ec;
  ec.setClusterTolerance(cluster_tolerance_);
  ec.setMinClusterSize(min_cluster_size_);
  ec.setMaxClusterSize(max_cluster_size_);
  ec.setSearchMethod(tree);
  ec.setInputCloud(cloud);
  ec.extract(cluster_indices);

  // ---- Extract valid clusters ----
  std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> valid_clusters;

  for (const auto & indices : cluster_indices) {
    // Extract this cluster's points
    pcl::PointCloud<pcl::PointXYZI>::Ptr cluster(new pcl::PointCloud<pcl::PointXYZI>);
    for (const auto & idx : indices.indices) {
      cluster->points.push_back(cloud->points[idx]);
    }
    cluster->width = cluster->points.size();
    cluster->height = 1;
    cluster->is_dense = true;

    // ---- Validate cluster by physical size ----
    pcl::PointXYZI min_pt, max_pt;
    pcl::getMinMax3D(*cluster, min_pt, max_pt);

    double dx = max_pt.x - min_pt.x;
    double dy = max_pt.y - min_pt.y;
    double dz = max_pt.z - min_pt.z;
    double max_dim = std::max({dx, dy, dz});
    double min_dim = std::min({dx, dy, dz});

    // Reject clusters that are too small (noise) or too large (merged objects)
    if (max_dim > max_box_size_ || min_dim < min_box_size_) {
      continue;
    }

    // Additional height check: objects should have some vertical extent
    // but not be excessively tall
    if (dz < 0.1 || dz > 5.0) {
      continue;
    }

    valid_clusters.push_back(cluster);
  }

  // ---- Publish colored cluster cloud ----
  auto colored_msg = create_colored_cloud(valid_clusters, msg->header);
  clusters_pub_->publish(colored_msg);

  // ---- Publish bounding box markers ----
  auto markers_msg = create_cluster_markers(valid_clusters, msg->header);
  markers_pub_->publish(markers_msg);

  auto end = std::chrono::high_resolution_clock::now();
  auto duration_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

  RCLCPP_DEBUG(this->get_logger(),
    "Clustering: %zu points → %zu raw clusters → %zu valid clusters | %.1f ms",
    cloud->points.size(), cluster_indices.size(), valid_clusters.size(), duration_ms);
}

sensor_msgs::msg::PointCloud2 ClusteringNode::create_colored_cloud(
  const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> & clusters,
  const std_msgs::msg::Header & header)
{
  // Use XYZRGB for colored visualization
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);

  for (size_t i = 0; i < clusters.size(); ++i) {
    // Pick a color for this cluster (cycle through predefined colors)
    const auto & color = COLORS[i % COLORS.size()];
    uint8_t r = static_cast<uint8_t>(color[0] * 255);
    uint8_t g = static_cast<uint8_t>(color[1] * 255);
    uint8_t b = static_cast<uint8_t>(color[2] * 255);

    for (const auto & pt : clusters[i]->points) {
      pcl::PointXYZRGB colored_pt;
      colored_pt.x = pt.x;
      colored_pt.y = pt.y;
      colored_pt.z = pt.z;
      colored_pt.r = r;
      colored_pt.g = g;
      colored_pt.b = b;
      colored_cloud->points.push_back(colored_pt);
    }
  }

  colored_cloud->width = colored_cloud->points.size();
  colored_cloud->height = 1;
  colored_cloud->is_dense = true;

  sensor_msgs::msg::PointCloud2 output;
  pcl::toROSMsg(*colored_cloud, output);
  output.header = header;
  return output;
}

visualization_msgs::msg::MarkerArray ClusteringNode::create_cluster_markers(
  const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> & clusters,
  const std_msgs::msg::Header & header)
{
  visualization_msgs::msg::MarkerArray marker_array;

  // First, delete old markers from previous frame
  for (int i = 0; i < prev_marker_count_; ++i) {
    visualization_msgs::msg::Marker delete_marker;
    delete_marker.header = header;
    delete_marker.ns = "clusters";
    delete_marker.id = i;
    delete_marker.action = visualization_msgs::msg::Marker::DELETE;
    marker_array.markers.push_back(delete_marker);
  }

  // Also delete old text markers
  for (int i = 0; i < prev_marker_count_; ++i) {
    visualization_msgs::msg::Marker delete_marker;
    delete_marker.header = header;
    delete_marker.ns = "cluster_labels";
    delete_marker.id = i;
    delete_marker.action = visualization_msgs::msg::Marker::DELETE;
    marker_array.markers.push_back(delete_marker);
  }

  // Create new markers for each cluster
  for (size_t i = 0; i < clusters.size(); ++i) {
    pcl::PointXYZI min_pt, max_pt;
    pcl::getMinMax3D(*clusters[i], min_pt, max_pt);

    // Compute centroid
    Eigen::Vector4f centroid;
    pcl::compute3DCentroid(*clusters[i], centroid);

    const auto & color = COLORS[i % COLORS.size()];

    // ---- Bounding box marker (wireframe cube) ----
    visualization_msgs::msg::Marker box_marker;
    box_marker.header = header;
    box_marker.ns = "clusters";
    box_marker.id = static_cast<int>(i);
    box_marker.type = visualization_msgs::msg::Marker::CUBE;
    box_marker.action = visualization_msgs::msg::Marker::ADD;

    // Position at center of bounding box
    box_marker.pose.position.x = (min_pt.x + max_pt.x) / 2.0;
    box_marker.pose.position.y = (min_pt.y + max_pt.y) / 2.0;
    box_marker.pose.position.z = (min_pt.z + max_pt.z) / 2.0;
    box_marker.pose.orientation.w = 1.0;

    // Size = bounding box dimensions
    box_marker.scale.x = max_pt.x - min_pt.x;
    box_marker.scale.y = max_pt.y - min_pt.y;
    box_marker.scale.z = max_pt.z - min_pt.z;

    // Semi-transparent color
    box_marker.color.r = color[0];
    box_marker.color.g = color[1];
    box_marker.color.b = color[2];
    box_marker.color.a = 0.3f;  // Semi-transparent

    box_marker.lifetime = rclcpp::Duration::from_seconds(0.15);
    marker_array.markers.push_back(box_marker);

    // ---- Text label with cluster info ----
    visualization_msgs::msg::Marker text_marker;
    text_marker.header = header;
    text_marker.ns = "cluster_labels";
    text_marker.id = static_cast<int>(i);
    text_marker.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    text_marker.action = visualization_msgs::msg::Marker::ADD;

    text_marker.pose.position.x = centroid[0];
    text_marker.pose.position.y = centroid[1];
    text_marker.pose.position.z = max_pt.z + 0.5;  // Above the object
    text_marker.pose.orientation.w = 1.0;

    text_marker.scale.z = 0.4;  // Text height

    text_marker.color.r = 1.0f;
    text_marker.color.g = 1.0f;
    text_marker.color.b = 1.0f;
    text_marker.color.a = 1.0f;

    // Show cluster ID and point count
    text_marker.text = "C" + std::to_string(i) +
                       " (" + std::to_string(clusters[i]->points.size()) + "pts)";

    text_marker.lifetime = rclcpp::Duration::from_seconds(0.15);
    marker_array.markers.push_back(text_marker);
  }

  prev_marker_count_ = static_cast<int>(clusters.size());
  return marker_array;
}

}  // namespace object_clustering
