# 2D Object Detection Result
# Single detected object in image space

std_msgs/Header header

# Bounding box (x_min, y_min, x_max, y_max)
float32 x_min
float32 y_min
float32 x_max
float32 y_max

# Object class information
string class_name
int32 class_id

# Detection confidence [0.0, 1.0]
float32 confidence

# Tracking ID (if tracking is enabled)
int32 track_id
