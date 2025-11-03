# 6D Pose Estimation Result
# Position (3D) + Orientation (quaternion) of detected object

std_msgs/Header header

# Object identifier
string class_name
int32 class_id
int32 track_id

# 6D pose in camera frame
geometry_msgs/Pose pose

# Pose estimation confidence [0.0, 1.0]
float32 confidence

# Point cloud associated with this object (optional)
sensor_msgs/PointCloud2 object_cloud

# Object dimensions (if known)
float32 width
float32 height
float32 depth

# Processing time for this pose estimation
float32 processing_time_ms
