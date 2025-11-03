# Grasp Pose for Robotic Manipulation
# Defines a potential grasp configuration

std_msgs/Header header

# Target object information
int32 object_track_id
string object_class

# Grasp pose in camera/world frame
geometry_msgs/Pose grasp_pose

# Pre-grasp pose (approach position)
geometry_msgs/Pose pre_grasp_pose

# Gripper configuration
float32 gripper_width  # Required gripper opening width in meters
float32 gripper_force  # Recommended gripper force in Newtons

# Quality metrics
float32 grasp_quality  # Overall grasp quality score [0.0, 1.0]
float32 reachability   # Reachability score [0.0, 1.0]
float32 collision_score # Collision-free score [0.0, 1.0]

# Grasp type
string grasp_type  # e.g., "top", "side", "pinch"
