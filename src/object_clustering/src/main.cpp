#include "object_clustering/clustering_node.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  auto node = std::make_shared<object_clustering::ClusteringNode>();
  rclcpp::spin(node);
  rclcpp::shutdown();
  return 0;
}
