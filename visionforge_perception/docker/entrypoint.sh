#!/bin/bash
set -e

# Source ROS2
source /opt/ros/humble/setup.bash

# Source VisionForge workspace if it exists
if [ -f /opt/visionforge/setup.bash ]; then
    source /opt/visionforge/setup.bash
fi

# If workspace exists in /workspace, source it too
if [ -f /workspace/install/setup.bash ]; then
    source /workspace/install/setup.bash
fi

# Execute the command
exec "$@"
