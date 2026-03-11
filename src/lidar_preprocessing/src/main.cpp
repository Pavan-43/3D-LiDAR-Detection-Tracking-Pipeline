#include "lidar_preprocessing/preprocessing_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<lidar_preprocessing::PreprocessingNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
