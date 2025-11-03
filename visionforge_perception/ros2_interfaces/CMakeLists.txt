cmake_minimum_required(VERSION 3.16)

# Find dependencies
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

# Generate custom messages
rosidl_generate_interfaces(${PROJECT_NAME}
  # Messages
  "msg/Detection2D.msg"
  "msg/Detection2DArray.msg"
  "msg/Pose6D.msg"
  "msg/Pose6DArray.msg"
  "msg/GraspPose.msg"
  "msg/GraspPoseArray.msg"
  "msg/PerformanceMetrics.msg"
  "msg/ObjectState.msg"
  "msg/CameraInfo.msg"

  # Services
  "srv/CalibrateHandEye.srv"
  "srv/DetectObjects.srv"
  "srv/EstimatePose.srv"
  "srv/ComputeGrasp.srv"
  "srv/SaveModel.srv"
  "srv/LoadModel.srv"

  # Actions
  "action/PickAndPlace.action"
  "action/TrackObject.action"
  "action/CalibrateCamera.action"

  DEPENDENCIES
    std_msgs
    sensor_msgs
    geometry_msgs
)
