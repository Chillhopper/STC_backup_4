cmake_minimum_required(VERSION 3.8)
project(nav_path_sender)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav2_msgs REQUIRED)


add_executable(path_sender src/path_sender.cpp)

target_include_directories(path_sender PRIVATE /usr/include/jsoncpp)
target_link_libraries(path_sender jsoncpp)

ament_target_dependencies(path_sender
  rclcpp rclcpp_action nav_msgs geometry_msgs nav2_msgs
)
target_link_libraries(path_sender jsoncpp)

install(TARGETS path_sender
  DESTINATION lib/${PROJECT_NAME}
)

ament_package()

