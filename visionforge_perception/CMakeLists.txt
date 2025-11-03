cmake_minimum_required(VERSION 3.16)
project(visionforge_perception LANGUAGES CXX CUDA)

# Set C++ standard
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Compiler flags
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall -Wextra -O3 -march=native")
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -O3 --use_fast_math")

# Find dependencies
find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(rclcpp_action REQUIRED)
find_package(rclcpp_components REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(visualization_msgs REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_geometry_msgs REQUIRED)
find_package(cv_bridge REQUIRED)

# Find CUDA
find_package(CUDA REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Find OpenCV with CUDA support
find_package(OpenCV 4.6 REQUIRED)

# Find PCL
find_package(PCL 1.10 REQUIRED COMPONENTS common io filters features kdtree)

# Find Eigen3
find_package(Eigen3 3.3 REQUIRED NO_MODULE)

# TensorRT
set(TensorRT_ROOT "/usr/local/tensorrt" CACHE PATH "TensorRT installation directory")
find_path(TensorRT_INCLUDE_DIR NvInfer.h
    HINTS ${TensorRT_ROOT}
    PATH_SUFFIXES include)
find_library(TensorRT_LIBRARY nvinfer
    HINTS ${TensorRT_ROOT}
    PATH_SUFFIXES lib)
find_library(TensorRT_PLUGIN_LIBRARY nvinfer_plugin
    HINTS ${TensorRT_ROOT}
    PATH_SUFFIXES lib)

if(NOT TensorRT_INCLUDE_DIR OR NOT TensorRT_LIBRARY)
    message(WARNING "TensorRT not found. Some features will be disabled.")
    set(TENSORRT_FOUND FALSE)
else()
    set(TENSORRT_FOUND TRUE)
    message(STATUS "Found TensorRT: ${TensorRT_LIBRARY}")
endif()

# Include directories
include_directories(
    ${CMAKE_CURRENT_SOURCE_DIR}/perception_pipeline/include
    ${CMAKE_CURRENT_SOURCE_DIR}/cuda_accelerators/include
    ${CMAKE_CURRENT_SOURCE_DIR}/calibration_tools/include
    ${CMAKE_CURRENT_SOURCE_DIR}/visualization/include
    ${CUDA_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
    ${PCL_INCLUDE_DIRS}
    ${EIGEN3_INCLUDE_DIR}
)

if(TENSORRT_FOUND)
    include_directories(${TensorRT_INCLUDE_DIR})
endif()

# Add subdirectories
add_subdirectory(ros2_interfaces)
add_subdirectory(cuda_accelerators)
add_subdirectory(perception_pipeline)
add_subdirectory(calibration_tools)
add_subdirectory(visualization)
add_subdirectory(benchmarks)

# Install launch files
install(DIRECTORY launch
    DESTINATION share/${PROJECT_NAME}/)

# Install config files
install(DIRECTORY perception_pipeline/config
    DESTINATION share/${PROJECT_NAME}/)

# Install scripts
install(DIRECTORY scripts
    DESTINATION share/${PROJECT_NAME}/
    USE_SOURCE_PERMISSIONS)

# Testing
if(BUILD_TESTING)
    find_package(ament_lint_auto REQUIRED)
    find_package(ament_cmake_gtest REQUIRED)
    ament_lint_auto_find_test_dependencies()
    add_subdirectory(tests)
endif()

ament_package()
