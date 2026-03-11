#ifndef OBJECT_TRACKING__TRACKING_NODE_HPP_
#define OBJECT_TRACKING__TRACKING_NODE_HPP_

#include <rclcpp/rclcpp.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include <Eigen/Dense>
#include <vector>
#include <unordered_map>

namespace object_tracking
{

/// Detection from the bbox fitting node (parsed from centroid markers)
struct Detection
{
  Eigen::Vector3f position;     // x, y, z
  Eigen::Vector3f dimensions;   // dx, dy, dz
  float yaw;
};

/// Kalman filter state for a single tracked object
struct KalmanState
{
  // State: [x, y, z, vx, vy, vz]  (position + velocity)
  Eigen::VectorXf x;   // State vector (6x1)
  Eigen::MatrixXf P;   // State covariance (6x6)
};

/// A single tracked object with persistent ID
struct Track
{
  int id;                       // Unique persistent track ID
  KalmanState kf;               // Kalman filter state
  Eigen::Vector3f dimensions;   // Latest bbox dimensions
  float yaw;                    // Latest yaw
  int age;                      // Frames since creation
  int hits;                     // Total successful matches
  int consecutive_misses;       // Consecutive frames without match
  bool confirmed;               // Track confirmed (hits >= threshold)

  enum class State { TENTATIVE, CONFIRMED, DELETED };
  State state;
};

/**
 * @brief Multi-object tracker using Kalman Filter + Hungarian Algorithm.
 *
 * Maintains persistent track IDs across frames. Uses a constant-velocity
 * Kalman filter for state prediction and the Hungarian algorithm for
 * optimal detection-to-track assignment.
 *
 * Subscribes: /lidar/bbox_centroids (MarkerArray — detections with encoded bbox info)
 * Publishes:  /lidar/tracked_objects (MarkerArray — tracked bounding boxes with IDs)
 */
class TrackingNode : public rclcpp::Node
{
public:
  explicit TrackingNode(const rclcpp::NodeOptions & options = rclcpp::NodeOptions());

private:
  void detections_callback(const visualization_msgs::msg::MarkerArray::SharedPtr msg);

  // ---- Kalman Filter operations ----
  KalmanState init_kalman(const Eigen::Vector3f & position);
  void predict(KalmanState & kf);
  void update(KalmanState & kf, const Eigen::Vector3f & measurement);

  // ---- Hungarian Algorithm ----
  /// Solve the assignment problem: given a cost matrix, find optimal assignment
  /// Returns vector of (track_idx, detection_idx) pairs
  std::vector<std::pair<int, int>> hungarian_assignment(
    const Eigen::MatrixXf & cost_matrix);

  // ---- Data Association ----
  /// Parse detections from the centroid marker array
  std::vector<Detection> parse_detections(
    const visualization_msgs::msg::MarkerArray::SharedPtr & msg);

  /// Build cost matrix: distance between predicted track positions and detections
  Eigen::MatrixXf build_cost_matrix(
    const std::vector<Track> & tracks,
    const std::vector<Detection> & detections);

  // ---- Visualization ----
  visualization_msgs::msg::MarkerArray create_track_markers(
    const std_msgs::msg::Header & header);

  // ---- State ----
  std::vector<Track> tracks_;
  int next_track_id_;
  int prev_marker_count_;

  // ---- Subscribers & Publishers ----
  rclcpp::Subscription<visualization_msgs::msg::MarkerArray>::SharedPtr det_sub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr tracked_pub_;

  // ---- Kalman Filter matrices (shared across all tracks) ----
  Eigen::MatrixXf F_;   // State transition (6x6)
  Eigen::MatrixXf H_;   // Measurement matrix (3x6)
  Eigen::MatrixXf Q_;   // Process noise (6x6)
  Eigen::MatrixXf R_;   // Measurement noise (3x3)

  float dt_;             // Time step (1/playback_rate)

  // ---- Parameters ----
  double max_association_dist_;  // Max distance for detection-track matching
  int confirm_hits_;             // Hits needed to confirm a track
  int max_misses_;               // Consecutive misses before deletion
};

}  // namespace object_tracking

#endif  // OBJECT_TRACKING__TRACKING_NODE_HPP_
