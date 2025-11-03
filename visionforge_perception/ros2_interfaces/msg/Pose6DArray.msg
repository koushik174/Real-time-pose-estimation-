# Array of 6D pose estimations

std_msgs/Header header

# Reference frame for all poses
string reference_frame

# Array of 6D poses
Pose6D[] poses

# Total processing time (detection + pose estimation)
float32 total_time_ms
