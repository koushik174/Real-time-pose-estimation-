# Extended Camera Information for RGB-D Sensors

std_msgs/Header header

# Camera type
string camera_type  # "realsense", "kinect", "zed", "custom"
string camera_model
string serial_number

# Calibration status
bool is_calibrated
bool hand_eye_calibrated

# Camera pose in world/robot frame
geometry_msgs/Pose camera_pose

# Intrinsic parameters
float64[9] rgb_intrinsic_matrix    # 3x3
float64[5] rgb_distortion_coeffs   # k1, k2, p1, p2, k3
float64[9] depth_intrinsic_matrix  # 3x3
float64[5] depth_distortion_coeffs

# Depth parameters
float32 depth_scale  # Scale factor to convert depth to meters
float32 min_depth_m
float32 max_depth_m

# Resolution
uint32 rgb_width
uint32 rgb_height
uint32 depth_width
uint32 depth_height

# Frame rate
float32 fps
