# Array of 2D detections

std_msgs/Header header

# Source image dimensions
uint32 image_width
uint32 image_height

# Array of detections
Detection2D[] detections

# Total inference time in milliseconds
float32 inference_time_ms
