#include "kitti_player/kitti_player_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<kitti_player::KittiPlayerNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
