#include "bbox_fitting/bbox_fitting_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<bbox_fitting::BBoxFittingNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
