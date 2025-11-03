# Tracked Object State (with velocity and acceleration)

std_msgs/Header header

# Object identification
int32 track_id
string class_name

# Current 6D pose
Pose6D pose

# Linear velocity (m/s)
geometry_msgs/Vector3 linear_velocity

# Angular velocity (rad/s)
geometry_msgs/Vector3 angular_velocity

# Kalman filter covariance
float64[36] covariance  # 6x6 covariance matrix

# Tracking state
bool is_tracked
float32 tracking_confidence
uint32 frames_tracked
uint32 frames_lost
