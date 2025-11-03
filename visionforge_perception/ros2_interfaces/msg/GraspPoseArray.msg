# Array of grasp poses ranked by quality

std_msgs/Header header

# Target object 6D pose
Pose6D object_pose

# Array of grasp candidates (sorted by quality)
GraspPose[] grasps

# Computation time
float32 computation_time_ms
