#include "object_tracking/tracking_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<object_tracking::TrackingNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
