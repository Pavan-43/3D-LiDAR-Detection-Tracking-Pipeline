cmake_minimum_required(VERSION 3.8)
project(lidar_preprocessing)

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
find_package(pcl_conversions REQUIRED)
find_package(pcl_ros REQUIRED)
find_package(PCL REQUIRED COMPONENTS common filters)

# ---- Build ----
add_executable(preprocessing_node
  src/main.cpp
  src/preprocessing_node.cpp
)

target_include_directories(preprocessing_node PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
  ${PCL_INCLUDE_DIRS}
)

target_link_libraries(preprocessing_node
  ${PCL_LIBRARIES}
)

ament_target_dependencies(preprocessing_node
  rclcpp
  sensor_msgs
  pcl_conversions
  pcl_ros
)

# ---- Install ----
install(TARGETS preprocessing_node
  DESTINATION lib/${PROJECT_NAME}
)

install(DIRECTORY include/
  DESTINATION include
)

ament_package()
