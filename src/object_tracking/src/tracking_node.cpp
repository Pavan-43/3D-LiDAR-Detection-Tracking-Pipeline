#include "object_tracking/tracking_node.hpp"
#include <chrono>
#include <cmath>
#include <limits>
#include <sstream>
#include <algorithm>
#include <numeric>

namespace object_tracking
{

// ============================================================
// Hungarian Algorithm Implementation (Munkres)
// Solves the linear assignment problem for an NxM cost matrix
// ============================================================

static std::vector<std::pair<int, int>> solve_hungarian(const Eigen::MatrixXf & cost)
{
  // Simple implementation for small matrices (< 100 objects)
  int n = cost.rows();
  int m = cost.cols();
  int sz = std::max(n, m);

  // Pad to square matrix
  Eigen::MatrixXf c = Eigen::MatrixXf::Zero(sz, sz);
  float big_val = 1e6f;
  c.setConstant(big_val);
  c.block(0, 0, n, m) = cost;

  // u[i] and v[j] are dual variables
  std::vector<float> u(sz + 1, 0), v(sz + 1, 0);
  std::vector<int> p(sz + 1, 0), way(sz + 1, 0);

  for (int i = 1; i <= sz; ++i) {
    p[0] = i;
    int j0 = 0;
    std::vector<float> minv(sz + 1, std::numeric_limits<float>::max());
    std::vector<bool> used(sz + 1, false);

    do {
      used[j0] = true;
      int i0 = p[j0], j1 = 0;
      float delta = std::numeric_limits<float>::max();

      for (int j = 1; j <= sz; ++j) {
        if (!used[j]) {
          float cur = c(i0 - 1, j - 1) - u[i0] - v[j];
          if (cur < minv[j]) {
            minv[j] = cur;
            way[j] = j0;
          }
          if (minv[j] < delta) {
            delta = minv[j];
            j1 = j;
          }
        }
      }

      for (int j = 0; j <= sz; ++j) {
        if (used[j]) {
          u[p[j]] += delta;
          v[j] -= delta;
        } else {
          minv[j] -= delta;
        }
      }

      j0 = j1;
    } while (p[j0] != 0);

    do {
      int j1 = way[j0];
      p[j0] = p[j1];
      j0 = j1;
    } while (j0);
  }

  // Extract assignment: p[j] = i means track i-1 assigned to detection j-1
  std::vector<std::pair<int, int>> result;
  for (int j = 1; j <= sz; ++j) {
    if (p[j] > 0 && p[j] <= n && j <= m) {
      result.push_back({p[j] - 1, j - 1});
    }
  }

  return result;
}

// ============================================================
// TrackingNode Implementation
// ============================================================

TrackingNode::TrackingNode(const rclcpp::NodeOptions & options)
: Node("object_tracking", options),
  next_track_id_(0),
  prev_marker_count_(0)
{
  // ---- Parameters ----
  this->declare_parameter<double>("max_association_dist", 5.0);
  this->declare_parameter<int>("confirm_hits", 2);
  this->declare_parameter<int>("max_misses", 8);
  this->declare_parameter<double>("dt", 0.1);
  this->declare_parameter<double>("process_noise_pos", 0.5);
  this->declare_parameter<double>("process_noise_vel", 1.0);
  this->declare_parameter<double>("measurement_noise", 0.3);

  max_association_dist_ = this->get_parameter("max_association_dist").as_double();
  confirm_hits_ = this->get_parameter("confirm_hits").as_int();
  max_misses_ = this->get_parameter("max_misses").as_int();
  dt_ = static_cast<float>(this->get_parameter("dt").as_double());
  float q_pos = static_cast<float>(this->get_parameter("process_noise_pos").as_double());
  float q_vel = static_cast<float>(this->get_parameter("process_noise_vel").as_double());
  float r_val = static_cast<float>(this->get_parameter("measurement_noise").as_double());

  // ---- Initialize Kalman matrices ----
  // State transition: constant velocity model
  // x(k+1) = F * x(k)
  // [x]     [1 0 0 dt 0  0 ] [x ]
  // [y]   = [0 1 0 0  dt 0 ] [y ]
  // [z]     [0 0 1 0  0  dt] [z ]
  // [vx]    [0 0 0 1  0  0 ] [vx]
  // [vy]    [0 0 0 0  1  0 ] [vy]
  // [vz]    [0 0 0 0  0  1 ] [vz]
  F_ = Eigen::MatrixXf::Identity(6, 6);
  F_(0, 3) = dt_;
  F_(1, 4) = dt_;
  F_(2, 5) = dt_;

  // Measurement matrix: we only observe position [x, y, z]
  H_ = Eigen::MatrixXf::Zero(3, 6);
  H_(0, 0) = 1.0f;
  H_(1, 1) = 1.0f;
  H_(2, 2) = 1.0f;

  // Process noise
  Q_ = Eigen::MatrixXf::Zero(6, 6);
  Q_(0, 0) = q_pos * q_pos;
  Q_(1, 1) = q_pos * q_pos;
  Q_(2, 2) = q_pos * q_pos;
  Q_(3, 3) = q_vel * q_vel;
  Q_(4, 4) = q_vel * q_vel;
  Q_(5, 5) = q_vel * q_vel;

  // Measurement noise
  R_ = Eigen::MatrixXf::Identity(3, 3) * (r_val * r_val);

  RCLCPP_INFO(this->get_logger(), "Tracking configuration:");
  RCLCPP_INFO(this->get_logger(), "  Max association distance: %.1f m", max_association_dist_);
  RCLCPP_INFO(this->get_logger(), "  Confirm after %d hits, delete after %d misses",
    confirm_hits_, max_misses_);
  RCLCPP_INFO(this->get_logger(), "  dt=%.2f, q_pos=%.2f, q_vel=%.2f, r=%.2f",
    dt_, q_pos, q_vel, r_val);

  // ---- Subscriber & Publisher ----
  auto sub_callback = std::bind(&TrackingNode::detections_callback, this, std::placeholders::_1);
  auto qos = rclcpp::QoS(10);
  det_sub_ = this->create_subscription<visualization_msgs::msg::MarkerArray>(
    "/lidar/bbox_centroids", qos, sub_callback);

  tracked_pub_ = this->create_publisher<visualization_msgs::msg::MarkerArray>(
    "/lidar/tracked_objects", 10);

  RCLCPP_INFO(this->get_logger(), "Tracking node ready. Listening on /lidar/bbox_centroids");
}

// ---- Kalman Filter operations ----

KalmanState TrackingNode::init_kalman(const Eigen::Vector3f & position)
{
  KalmanState kf;
  kf.x = Eigen::VectorXf::Zero(6);
  kf.x.head<3>() = position;
  // Initial velocity = 0

  kf.P = Eigen::MatrixXf::Identity(6, 6);
  // Higher uncertainty for velocity since we don't know it yet
  kf.P(3, 3) = 10.0f;
  kf.P(4, 4) = 10.0f;
  kf.P(5, 5) = 10.0f;

  return kf;
}

void TrackingNode::predict(KalmanState & kf)
{
  // Predict state: x = F * x
  kf.x = F_ * kf.x;
  // Predict covariance: P = F * P * F^T + Q
  kf.P = F_ * kf.P * F_.transpose() + Q_;
}

void TrackingNode::update(KalmanState & kf, const Eigen::Vector3f & measurement)
{
  // Innovation: y = z - H * x
  Eigen::Vector3f y = measurement - H_ * kf.x;
  // Innovation covariance: S = H * P * H^T + R
  Eigen::Matrix3f S = H_ * kf.P * H_.transpose() + R_;
  // Kalman gain: K = P * H^T * S^(-1)
  Eigen::MatrixXf K = kf.P * H_.transpose() * S.inverse();  // 6x3
  // Update state: x = x + K * y
  kf.x = kf.x + K * y;
  // Update covariance: P = (I - K * H) * P
  Eigen::MatrixXf I = Eigen::MatrixXf::Identity(6, 6);
  kf.P = (I - K * H_) * kf.P;
}

// ---- Parse detections from markers ----

std::vector<Detection> TrackingNode::parse_detections(
  const visualization_msgs::msg::MarkerArray::SharedPtr & msg)
{
  std::vector<Detection> detections;

  for (const auto & marker : msg->markers) {
    // Skip DELETE markers
    if (marker.action == visualization_msgs::msg::Marker::DELETE) {
      continue;
    }

    Detection det;
    det.position = Eigen::Vector3f(
      marker.pose.position.x,
      marker.pose.position.y,
      marker.pose.position.z);

    // Parse encoded bbox info from text field: "cx,cy,cz,dx,dy,dz,yaw"
    if (!marker.text.empty()) {
      std::istringstream ss(marker.text);
      std::string token;
      std::vector<float> values;
      while (std::getline(ss, token, ',')) {
        try {
          values.push_back(std::stof(token));
        } catch (...) {
          break;
        }
      }
      if (values.size() >= 7) {
        det.dimensions = Eigen::Vector3f(values[3], values[4], values[5]);
        det.yaw = values[6];
      } else {
        det.dimensions = Eigen::Vector3f(1.0f, 1.0f, 1.0f);
        det.yaw = 0.0f;
      }
    } else {
      det.dimensions = Eigen::Vector3f(1.0f, 1.0f, 1.0f);
      det.yaw = 0.0f;
    }

    detections.push_back(det);
  }

  return detections;
}

// ---- Build cost matrix ----

Eigen::MatrixXf TrackingNode::build_cost_matrix(
  const std::vector<Track> & tracks,
  const std::vector<Detection> & detections)
{
  int n = static_cast<int>(tracks.size());
  int m = static_cast<int>(detections.size());

  Eigen::MatrixXf cost(n, m);

  for (int i = 0; i < n; ++i) {
    Eigen::Vector3f predicted_pos = tracks[i].kf.x.head<3>();
    for (int j = 0; j < m; ++j) {
      float dist = (predicted_pos - detections[j].position).norm();
      cost(i, j) = dist;
    }
  }

  return cost;
}

// ---- Hungarian assignment wrapper ----

std::vector<std::pair<int, int>> TrackingNode::hungarian_assignment(
  const Eigen::MatrixXf & cost_matrix)
{
  return solve_hungarian(cost_matrix);
}

// ---- Main tracking callback ----

void TrackingNode::detections_callback(const visualization_msgs::msg::MarkerArray::SharedPtr msg)
{
  auto start = std::chrono::high_resolution_clock::now();

  auto detections = parse_detections(msg);

  // ---- Step 1: Predict all existing tracks ----
  for (auto & track : tracks_) {
    predict(track.kf);
    track.age++;
  }

  // ---- Step 2: Data association (Hungarian algorithm) ----
  std::vector<bool> track_matched(tracks_.size(), false);
  std::vector<bool> det_matched(detections.size(), false);

  if (!tracks_.empty() && !detections.empty()) {
    auto cost_matrix = build_cost_matrix(tracks_, detections);
    auto assignments = hungarian_assignment(cost_matrix);

    for (const auto & [track_idx, det_idx] : assignments) {
      // Only accept if distance is within threshold
      float dist = cost_matrix(track_idx, det_idx);
      if (dist < max_association_dist_) {
        // ---- Step 3: Update matched tracks ----
        update(tracks_[track_idx].kf, detections[det_idx].position);
        tracks_[track_idx].dimensions = detections[det_idx].dimensions;
        tracks_[track_idx].yaw = detections[det_idx].yaw;
        tracks_[track_idx].hits++;
        tracks_[track_idx].consecutive_misses = 0;

        // Promote to confirmed if enough hits
        if (tracks_[track_idx].hits >= confirm_hits_ &&
            tracks_[track_idx].state == Track::State::TENTATIVE) {
          tracks_[track_idx].state = Track::State::CONFIRMED;
          tracks_[track_idx].confirmed = true;
        }

        track_matched[track_idx] = true;
        det_matched[det_idx] = true;
      }
    }
  }

  // ---- Step 4: Handle unmatched tracks (increment miss counter) ----
  for (size_t i = 0; i < tracks_.size(); ++i) {
    if (!track_matched[i]) {
      tracks_[i].consecutive_misses++;
      if (tracks_[i].consecutive_misses > max_misses_) {
        tracks_[i].state = Track::State::DELETED;
      }
    }
  }

  // ---- Step 5: Create new tracks for unmatched detections ----
  for (size_t j = 0; j < detections.size(); ++j) {
    if (!det_matched[j]) {
      Track new_track;
      new_track.id = next_track_id_++;
      new_track.kf = init_kalman(detections[j].position);
      new_track.dimensions = detections[j].dimensions;
      new_track.yaw = detections[j].yaw;
      new_track.age = 1;
      new_track.hits = 1;
      new_track.consecutive_misses = 0;
      new_track.confirmed = false;
      new_track.state = Track::State::TENTATIVE;
      tracks_.push_back(new_track);
    }
  }

  // ---- Step 6: Remove deleted tracks ----
  tracks_.erase(
    std::remove_if(tracks_.begin(), tracks_.end(),
      [](const Track & t) { return t.state == Track::State::DELETED; }),
    tracks_.end());

  // ---- Step 7: Publish tracked objects ----
  std_msgs::msg::Header header;
  if (!msg->markers.empty()) {
    header = msg->markers[0].header;
  } else {
    header.stamp = this->get_clock()->now();
    header.frame_id = "velodyne";
  }

  auto track_markers = create_track_markers(header);
  tracked_pub_->publish(track_markers);

  auto end = std::chrono::high_resolution_clock::now();
  auto duration_ms = std::chrono::duration_cast<std::chrono::microseconds>(end - start).count() / 1000.0;

  // Count confirmed tracks
  int confirmed = 0;
  for (const auto & t : tracks_) {
    if (t.confirmed) confirmed++;
  }

  RCLCPP_INFO(this->get_logger(),
    "Tracking: %zu detections, %zu tracks (%d confirmed) | %.1f ms",
    detections.size(), tracks_.size(), confirmed, duration_ms);
}

// ---- Visualization ----

visualization_msgs::msg::MarkerArray TrackingNode::create_track_markers(
  const std_msgs::msg::Header & header)
{
  visualization_msgs::msg::MarkerArray marker_array;

  // Delete old markers
  for (int i = 0; i < prev_marker_count_ * 4; ++i) {
    for (const auto & ns : {"track_boxes", "track_labels", "track_velocity", "track_trail"}) {
      visualization_msgs::msg::Marker del;
      del.header = header;
      del.ns = ns;
      del.id = i;
      del.action = visualization_msgs::msg::Marker::DELETE;
      marker_array.markers.push_back(del);
    }
  }

  // Distinct colors for track IDs
  static const std::vector<std::array<float, 3>> TRACK_COLORS = {
    {0.0f, 1.0f, 0.0f},   // Green
    {0.0f, 0.5f, 1.0f},   // Light blue
    {1.0f, 0.8f, 0.0f},   // Gold
    {1.0f, 0.0f, 0.5f},   // Pink
    {0.5f, 1.0f, 0.0f},   // Lime
    {0.0f, 1.0f, 0.8f},   // Teal
    {1.0f, 0.4f, 0.0f},   // Orange
    {0.6f, 0.0f, 1.0f},   // Violet
    {1.0f, 1.0f, 0.5f},   // Light yellow
    {0.0f, 0.8f, 0.4f},   // Emerald
  };

  int marker_count = 0;

  for (const auto & track : tracks_) {
    // Only show confirmed tracks (reduces visual noise)
    if (!track.confirmed) continue;

    const auto & color = TRACK_COLORS[track.id % TRACK_COLORS.size()];
    float qz = std::sin(track.yaw / 2.0f);
    float qw = std::cos(track.yaw / 2.0f);

    Eigen::Vector3f pos = track.kf.x.head<3>();
    Eigen::Vector3f vel = track.kf.x.tail<3>();
    float speed = vel.head<2>().norm();  // 2D speed (x-y plane)

    // ---- Bounding box ----
    visualization_msgs::msg::Marker box;
    box.header = header;
    box.ns = "track_boxes";
    box.id = track.id;
    box.type = visualization_msgs::msg::Marker::CUBE;
    box.action = visualization_msgs::msg::Marker::ADD;

    box.pose.position.x = pos.x();
    box.pose.position.y = pos.y();
    box.pose.position.z = pos.z();
    box.pose.orientation.z = qz;
    box.pose.orientation.w = qw;

    box.scale.x = std::max(track.dimensions.x(), 0.1f);
    box.scale.y = std::max(track.dimensions.y(), 0.1f);
    box.scale.z = std::max(track.dimensions.z(), 0.1f);

    box.color.r = color[0];
    box.color.g = color[1];
    box.color.b = color[2];
    box.color.a = 0.4f;

    box.lifetime = rclcpp::Duration::from_seconds(0.2);
    marker_array.markers.push_back(box);

    // ---- Label with track ID and speed ----
    visualization_msgs::msg::Marker label;
    label.header = header;
    label.ns = "track_labels";
    label.id = track.id;
    label.type = visualization_msgs::msg::Marker::TEXT_VIEW_FACING;
    label.action = visualization_msgs::msg::Marker::ADD;

    label.pose.position.x = pos.x();
    label.pose.position.y = pos.y();
    label.pose.position.z = pos.z() + track.dimensions.z() / 2.0f + 0.5f;
    label.pose.orientation.w = 1.0;

    label.scale.z = 0.5;

    label.color.r = color[0];
    label.color.g = color[1];
    label.color.b = color[2];
    label.color.a = 1.0f;

    char buf[64];
    snprintf(buf, sizeof(buf), "T%d | %.1f m/s", track.id, speed);
    label.text = std::string(buf);

    label.lifetime = rclcpp::Duration::from_seconds(0.2);
    marker_array.markers.push_back(label);

    // ---- Velocity arrow ----
    if (speed > 0.3f) {  // Only show arrow if moving
      visualization_msgs::msg::Marker arrow;
      arrow.header = header;
      arrow.ns = "track_velocity";
      arrow.id = track.id;
      arrow.type = visualization_msgs::msg::Marker::ARROW;
      arrow.action = visualization_msgs::msg::Marker::ADD;

      // Arrow from current position to predicted position
      geometry_msgs::msg::Point start_pt, end_pt;
      start_pt.x = pos.x();
      start_pt.y = pos.y();
      start_pt.z = pos.z();

      // Predict 1 second ahead for visualization
      end_pt.x = pos.x() + vel.x();
      end_pt.y = pos.y() + vel.y();
      end_pt.z = pos.z();

      arrow.points.push_back(start_pt);
      arrow.points.push_back(end_pt);

      arrow.scale.x = 0.1;  // Shaft diameter
      arrow.scale.y = 0.2;  // Head diameter
      arrow.scale.z = 0.0;

      // Color based on speed: green (slow) → red (fast)
      float speed_norm = std::min(speed / 15.0f, 1.0f);
      arrow.color.r = speed_norm;
      arrow.color.g = 1.0f - speed_norm;
      arrow.color.b = 0.0f;
      arrow.color.a = 0.9f;

      arrow.lifetime = rclcpp::Duration::from_seconds(0.2);
      marker_array.markers.push_back(arrow);
    }

    marker_count++;
  }

  prev_marker_count_ = marker_count;
  return marker_array;
}

}  // namespace object_tracking
