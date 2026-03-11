#include "ground_removal/ground_removal_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<ground_removal::GroundRemovalNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
