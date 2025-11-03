#!/bin/bash
# VisionForge Dependency Installation Script

set -e

echo "=================================="
echo "VisionForge Dependency Installer"
echo "=================================="

# Detect OS
if [ -f /etc/os-release ]; then
    . /etc/os-release
    OS=$NAME
    VER=$VERSION_ID
else
    echo "Cannot detect OS. Exiting."
    exit 1
fi

echo "Detected OS: $OS $VER"

# Check if running Ubuntu 22.04
if [[ "$OS" != *"Ubuntu"* ]] || [[ "$VER" != "22.04" ]]; then
    echo "Warning: This script is designed for Ubuntu 22.04. Proceed with caution."
    read -p "Continue? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

# Update system
echo "Updating system packages..."
sudo apt-get update
sudo apt-get upgrade -y

# Install ROS2 Humble
echo "Installing ROS2 Humble..."
if ! command -v ros2 &> /dev/null; then
    sudo add-apt-repository universe -y
    sudo curl -sSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key -o /usr/share/keyrings/ros-archive-keyring.gpg
    echo "deb [arch=$(dpkg --print-architecture) signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros2/ubuntu $(. /etc/os-release && echo $UBUNTU_CODENAME) main" | sudo tee /etc/apt/sources.list.d/ros2.list > /dev/null
    sudo apt-get update
    sudo apt-get install -y ros-humble-desktop
    sudo apt-get install -y python3-colcon-common-extensions
    echo "source /opt/ros/humble/setup.bash" >> ~/.bashrc
else
    echo "ROS2 already installed."
fi

# Install build tools
echo "Installing build tools..."
sudo apt-get install -y \
    build-essential \
    cmake \
    ninja-build \
    git \
    wget \
    curl

# Install OpenCV dependencies
echo "Installing OpenCV..."
sudo apt-get install -y \
    libopencv-dev \
    python3-opencv

# Install PCL
echo "Installing Point Cloud Library..."
sudo apt-get install -y \
    libpcl-dev \
    pcl-tools

# Install Eigen3
echo "Installing Eigen3..."
sudo apt-get install -y libeigen3-dev

# Install Boost
echo "Installing Boost..."
sudo apt-get install -y libboost-all-dev

# Install YAML-CPP
echo "Installing YAML-CPP..."
sudo apt-get install -y libyaml-cpp-dev

# Install Google libraries
echo "Installing Google libraries..."
sudo apt-get install -y \
    libgoogle-glog-dev \
    libgflags-dev

# Install Ceres Solver
echo "Installing Ceres Solver..."
sudo apt-get install -y libceres-dev

# Install RealSense SDK (optional)
echo "Installing Intel RealSense SDK..."
read -p "Install RealSense SDK? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    sudo apt-key adv --keyserver keyserver.ubuntu.com --recv-key F6E65AC044F831AC80A06380C8B3A55A6F3EFCDE || \
    sudo apt-key adv --keyserver hkp://keyserver.ubuntu.com:80 --recv-key F6E65AC044F831AC80A06380C8B3A55A6F3EFCDE
    sudo add-apt-repository "deb https://librealsense.intel.com/Debian/apt-repo $(lsb_release -cs) main" -y
    sudo apt-get update
    sudo apt-get install -y librealsense2-dev librealsense2-dkms
fi

# Check for CUDA
echo "Checking for CUDA..."
if command -v nvcc &> /dev/null; then
    CUDA_VERSION=$(nvcc --version | grep "release" | awk '{print $5}' | cut -d',' -f1)
    echo "CUDA $CUDA_VERSION detected."
else
    echo "CUDA not found. Please install CUDA 11.8 or newer from:"
    echo "https://developer.nvidia.com/cuda-downloads"
    echo "VisionForge requires CUDA for optimal performance."
fi

# Check for TensorRT
echo "Checking for TensorRT..."
if [ -d "/usr/local/tensorrt" ] || [ -d "/usr/lib/x86_64-linux-gnu/libnvinfer.so" ]; then
    echo "TensorRT detected."
else
    echo "TensorRT not found. Please install TensorRT 8.5 or newer from:"
    echo "https://developer.nvidia.com/tensorrt"
    echo "Installation instructions:"
    echo "1. Download TensorRT tar file"
    echo "2. Extract to /usr/local/tensorrt"
    echo "3. Add to LD_LIBRARY_PATH"
fi

# Install Python packages
echo "Installing Python packages..."
pip3 install --upgrade pip
pip3 install \
    numpy \
    matplotlib \
    onnx \
    onnxruntime-gpu \
    ultralytics \
    opencv-python

# Initialize rosdep
echo "Initializing rosdep..."
sudo rosdep init || true
rosdep update

echo "=================================="
echo "Installation complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Source ROS2: source /opt/ros/humble/setup.bash"
echo "2. Build VisionForge: cd visionforge_perception && colcon build"
echo "3. Source workspace: source install/setup.bash"
echo ""
echo "For CUDA/TensorRT support, ensure they are properly installed."
echo "See README.md for more information."
