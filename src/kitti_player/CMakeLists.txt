cmake_minimum_required(VERSION 3.8)
project(kitti_player)

# Default to C++17
if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ---- Find dependencies ----
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(pcl_conversions REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(PCL REQUIRED COMPONENTS common io)

# ---- Build ----
add_executable(kitti_player_node
  src/main.cpp
  src/kitti_player_node.cpp
)

target_include_directories(kitti_player_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)

target_link_libraries(kitti_player_node
  ${PCL_LIBRARIES}
)

ament_target_dependencies(kitti_player_node
  rclcpp
  sensor_msgs
  std_msgs
  pcl_conversions
  pcl_ros
)

# ---- Install ----
install(TARGETS kitti_player_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

ament_package()
