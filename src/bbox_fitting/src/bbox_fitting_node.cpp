#include "bbox_fitting/bbox_fitting_node.hpp"
#include <chrono>
#include <cmath>
#include <map>
#include <tuple>

namespace bbox_fitting
{

BBoxFittingNode::BBoxFittingNode(const rclcpp::NodeOptions & options)
: Node("bbox_fitting", options),
  prev_marker_count_(0)
{
  this->declare_parameter<int>("min_points_for_pca", 10);
  min_points_for_pca_ = static_cast<double>(this->get_parameter("min_points_for_pca").as_int());

  // Subscribe to the colored cluster cloud
  cloud_sub_ = this->create_subscription<sensor_msgs::msg::PointCloud2>(
    "/lidar/clusters", rclcpp::QoS(10),
    std::bind(&BBoxFittingNode::cloud_callback, this, std::placeholders::_1));

  bbox_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
    "/lidar/bboxes", 10);

  centroid_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
    "/lidar/bbox_centroids", 10);

  RCLCPP_INFO(this->get_logger(), "BBox fitting node ready. Listening on /lidar/clusters");
}

void BBoxFittingNode::cloud_callback(const sensor_msgs::msg::PointCloud2::SharedPtr msg)
{
  auto start = std::chrono::high_resolution_clock::now();

  // Convert to colored PCL cloud
  pcl::PointCloud<pcl::PointXYZRGB>::Ptr colored_cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
  pcl::fromROSMsg(*msg, *colored_cloud);

  if (colored_cloud->points.empty()) {
    return;
  }

  // Separate back into individual clusters by color
  auto clusters = separate_clusters(colored_cloud);

  // Fit oriented bounding boxes to each cluster
  std::vector<OrientedBBox> bboxes;
  for (size_t i = 0; i < clusters.size(); ++i) {
    if (static_cast<double>(clusters[i]->points.size()) >= min_points_for_pca_) {
      auto bbox = fit_oriented_bbox(clusters[i], static_cast<int>(i));
      bboxes.push_back(bbox);
    }
  }

  // Publish oriented bounding box markers
  auto bbox_markers = create_bbox_markers(bboxes, msg->header);
  bbox_pub_->publish(bbox_markers);

  // Publish centroid markers (used by the tracker)
  visualization_msgs::msg::MarkerArray centroid_markers;

  // Delete old centroid markers
  for (int i = 0; i < prev_marker_count_; ++i) {
    visualization_msgs::msg::Marker del;
    del.header = msg->header;
    del.ns = "centroids";
    del.id = i;
    del.action = visualization_msgs::msg::Marker::DELETE;
    centroid_markers.markers.push_back(del);
  }

  for (size_t i = 0; i < bboxes.size(); ++i) {
    visualization_msgs::msg::Marker m;
    m.header = msg->header;
    m.ns = "centroids";
    m.id = static_cast<int>(i);
    m.type = visualization_msgs::msg::Marker::SPHERE;
    m.action = visualization_msgs::msg::Marker::ADD;
    m.pose.position.x = bboxes[i].center.x();
    m.pose.position.y = bboxes[i].center.y();
    m.pose.position.z = bboxes[i].center.z();
    m.pose.orientation.w = 1.0;
    m.scale.x = 0.3;
    m.scale.y = 0.3;
    m.scale.z = 0.3;
    m.color.r = 1.0f;
    m.color.g = 1.0f;
    m.color.b = 0.0f;
    m.color.a = 1.0f;
    m.lifetime = rclcpp::Duration::from_seconds(0.15);

    // Encode bbox info in the text field for the tracker to parse
    // Format: "cx,cy,cz,dx,dy,dz,yaw"
    m.text = std::to_string(bboxes[i].center.x()) + "," +
             std::to_string(bboxes[i].center.y()) + "," +
             std::to_string(bboxes[i].center.z()) + "," +
             std::to_string(bboxes[i].dimensions.x()) + "," +
             std::to_string(bboxes[i].dimensions.y()) + "," +
             std::to_string(bboxes[i].dimensions.z()) + "," +
             std::to_string(bboxes[i].yaw);

    centroid_markers.markers.push_back(m);
  }
  centroid_pub_->publish(centroid_markers);

  prev_marker_count_ = static_cast<int>(bboxes.size());

  auto end = std::chrono::high_resolution_clock::now();
  auto duration_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

  RCLCPP_INFO(this->get_logger(),
    "BBox fitting: %zu clusters → %zu bboxes | %.1f ms",
    clusters.size(), bboxes.size(), duration_ms);
}

std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> BBoxFittingNode::separate_clusters(
  const pcl::PointCloud<pcl::PointXYZRGB>::Ptr & colored_cloud)
{
  // Group points by their RGB color (each cluster has a unique color)
  std::map<std::tuple<uint8_t, uint8_t, uint8_t>, pcl::PointCloud<pcl::PointXYZI>::Ptr> color_map;

  for (const auto & pt : colored_cloud->points) {
    auto key = std::make_tuple(pt.r, pt.g, pt.b);

    if (color_map.find(key) == color_map.end()) {
      color_map[key] = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>);
    }

    pcl::PointXYZI p;
    p.x = pt.x;
    p.y = pt.y;
    p.z = pt.z;
    p.intensity = 0.0f;
    color_map[key]->points.push_back(p);
  }

  std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> clusters;
  for (auto & [color, cloud] : color_map) {
    cloud->width = cloud->points.size();
    cloud->height = 1;
    cloud->is_dense = true;
    clusters.push_back(cloud);
  }

  return clusters;
}

OrientedBBox BBoxFittingNode::fit_oriented_bbox(
  const pcl::PointCloud<pcl::PointXYZI>::Ptr & cluster, int cluster_id)
{
  OrientedBBox bbox;
  bbox.cluster_id = cluster_id;
  bbox.num_points = cluster->points.size();

  // Compute centroid
  Eigen::Vector4f centroid_4f;
  pcl::compute3DCentroid(*cluster, centroid_4f);
  bbox.center = centroid_4f.head<3>();

  // ---- PCA-based oriented bounding box ----
  // Project points to 2D (bird's eye view: x-y plane) for yaw estimation
  // This gives better vehicle alignment than full 3D PCA

  // Compute 2D covariance matrix (x, y only)
  Eigen::MatrixXf points_2d(cluster->points.size(), 2);
  for (size_t i = 0; i < cluster->points.size(); ++i) {
    points_2d(i, 0) = cluster->points[i].x - centroid_4f[0];
    points_2d(i, 1) = cluster->points[i].y - centroid_4f[1];
  }

  // Covariance matrix
  Eigen::Matrix2f cov = (points_2d.transpose() * points_2d) / static_cast<float>(cluster->points.size() - 1);

  // Eigen decomposition for principal axes
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix2f> solver(cov);
  Eigen::Matrix2f eigen_vectors = solver.eigenvectors();

  // The eigenvector corresponding to the largest eigenvalue is the main axis
  // Columns are sorted by eigenvalue (ascending), so col(1) is the principal axis
  Eigen::Vector2f principal_axis = eigen_vectors.col(1);

  // Compute yaw angle from principal axis
  bbox.yaw = std::atan2(principal_axis.y(), principal_axis.x());

  // ---- Compute oriented bounding box dimensions ----
  // Rotate all points so the principal axis aligns with x-axis
  float cos_yaw = std::cos(-bbox.yaw);
  float sin_yaw = std::sin(-bbox.yaw);

  float min_x = std::numeric_limits<float>::max();
  float max_x = std::numeric_limits<float>::lowest();
  float min_y = std::numeric_limits<float>::max();
  float max_y = std::numeric_limits<float>::lowest();
  float min_z = std::numeric_limits<float>::max();
  float max_z = std::numeric_limits<float>::lowest();

  for (const auto & pt : cluster->points) {
    // Translate to centroid
    float dx = pt.x - centroid_4f[0];
    float dy = pt.y - centroid_4f[1];

    // Rotate to aligned frame
    float rx = cos_yaw * dx - sin_yaw * dy;
    float ry = sin_yaw * dx + cos_yaw * dy;

    min_x = std::min(min_x, rx);
    max_x = std::max(max_x, rx);
    min_y = std::min(min_y, ry);
    max_y = std::max(max_y, ry);
    min_z = std::min(min_z, pt.z);
    max_z = std::max(max_z, pt.z);
  }

  // Dimensions in the aligned frame
  bbox.dimensions.x() = max_x - min_x;  // Length (along principal axis)
  bbox.dimensions.y() = max_y - min_y;  // Width
  bbox.dimensions.z() = max_z - min_z;  // Height

  // Adjust center to account for asymmetry in the rotated frame
  float center_offset_x = (min_x + max_x) / 2.0f;
  float center_offset_y = (min_y + max_y) / 2.0f;

  // Rotate offset back to world frame and add to centroid
  bbox.center.x() += std::cos(bbox.yaw) * center_offset_x - std::sin(bbox.yaw) * center_offset_y;
  bbox.center.y() += std::sin(bbox.yaw) * center_offset_x + std::cos(bbox.yaw) * center_offset_y;
  bbox.center.z() = (min_z + max_z) / 2.0f;

  return bbox;
}

visualization_msgs::msg::MarkerArray BBoxFittingNode::create_bbox_markers(
  const std::vector<OrientedBBox> & bboxes,
  const std_msgs::msg::Header & header)
{
  visualization_msgs::msg::MarkerArray marker_array;

  // Delete old markers
  for (int i = 0; i < prev_marker_count_; ++i) {
    visualization_msgs::msg::Marker del;
    del.header = header;
    del.ns = "oriented_bboxes";
    del.id = i;
    del.action = visualization_msgs::msg::Marker::DELETE;
    marker_array.markers.push_back(del);

    visualization_msgs::msg::Marker del_text;
    del_text.header = header;
    del_text.ns = "bbox_labels";
    del_text.id = i;
    del_text.action = visualization_msgs::msg::Marker::DELETE;
    marker_array.markers.push_back(del_text);

    visualization_msgs::msg::Marker del_arrow;
    del_arrow.header = header;
    del_arrow.ns = "bbox_direction";
    del_arrow.id = i;
    del_arrow.action = visualization_msgs::msg::Marker::DELETE;
    marker_array.markers.push_back(del_arrow);
  }

  for (size_t i = 0; i < bboxes.size(); ++i) {
    const auto & bbox = bboxes[i];

    // Convert yaw to quaternion (rotation around z-axis)
    float half_yaw = bbox.yaw / 2.0f;
    float qw = std::cos(half_yaw);
    float qz = std::sin(half_yaw);

    // ---- Oriented bounding box (wireframe style using LINE_LIST) ----
    visualization_msgs::msg::Marker box;
    box.header = header;
    box.ns = "oriented_bboxes";
    box.id = static_cast<int>(i);
    box.type = visualization_msgs::msg::Marker::CUBE;
    box.action = visualization_msgs::msg::Marker::ADD;

    box.pose.position.x = bbox.center.x();
    box.pose.position.y = bbox.center.y();
    box.pose.position.z = bbox.center.z();
    box.pose.orientation.x = 0.0;
    box.pose.orientation.y = 0.0;
    box.pose.orientation.z = qz;
    box.pose.orientation.w = qw;

    box.scale.x = std::max(bbox.dimensions.x(), 0.1f);
    box.scale.y = std::max(bbox.dimensions.y(), 0.1f);
    box.scale.z = std::max(bbox.dimensions.z(), 0.1f);

    // Cyan color, semi-transparent
    box.color.r = 0.0f;
    box.color.g = 1.0f;
    box.color.b = 1.0f;
    box.color.a = 0.25f;

    box.lifetime = rclcpp::Duration::from_seconds(0.15);
    marker_array.markers.push_back(box);

    // ---- Direction arrow showing principal axis ----
    visualization_msgs::msg::Marker arrow;
    arrow.header = header;
    arrow.ns = "bbox_direction";
    arrow.id = static_cast<int>(i);
    arrow.type = visualization_msgs::msg::Marker::ARROW;
    arrow.action = visualization_msgs::msg::Marker::ADD;

    arrow.pose.position.x = bbox.center.x();
    arrow.pose.position.y = bbox.center.y();
    arrow.pose.position.z = bbox.center.z();
    arrow.pose.orientation.x = 0.0;
    arrow.pose.orientation.y = 0.0;
    arrow.pose.orientation.z = qz;
    arrow.pose.orientation.w = qw;

    // Arrow length proportional to box length
    arrow.scale.x = bbox.dimensions.x() * 0.8f;  // Arrow length
    arrow.scale.y = 0.1f;  // Arrow width
    arrow.scale.z = 0.1f;  // Arrow height

    arrow.color.r = 1.0f;
    arrow.color.g = 0.5f;
    arrow.color.b = 0.0f;
    arrow.color.a = 0.9f;

    arrow.lifetime = rclcpp::Duration::from_seconds(0.15);
    marker_array.markers.push_back(arrow);

    // ---- Text label with dimensions ----
    visualization_msgs::msg::Marker text;
    text.header = header;
    text.ns = "bbox_labels";
    text.id = static_cast<int>(i);
    text.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    text.action = visualization_msgs::msg::Marker::ADD;

    text.pose.position.x = bbox.center.x();
    text.pose.position.y = bbox.center.y();
    text.pose.position.z = bbox.center.z() + bbox.dimensions.z() / 2.0f + 0.3f;
    text.pose.orientation.w = 1.0;

    text.scale.z = 0.35;

    text.color.r = 1.0f;
    text.color.g = 1.0f;
    text.color.b = 1.0f;
    text.color.a = 1.0f;

    // Show dimensions: LxWxH
    char buf[64];
    snprintf(buf, sizeof(buf), "%.1fx%.1fx%.1fm",
             bbox.dimensions.x(), bbox.dimensions.y(), bbox.dimensions.z());
    text.text = std::string(buf);

    text.lifetime = rclcpp::Duration::from_seconds(0.15);
    marker_array.markers.push_back(text);
  }

  return marker_array;
}

}  // namespace bbox_fitting
