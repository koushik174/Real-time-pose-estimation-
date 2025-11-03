# Real-time Performance Metrics

std_msgs/Header header

# Pipeline stage timings (milliseconds)
float32 image_acquisition_ms
float32 preprocessing_ms
float32 detection_ms
float32 pose_estimation_ms
float32 tracking_ms
float32 grasp_computation_ms
float32 total_pipeline_ms

# FPS metrics
float32 current_fps
float32 average_fps
float32 min_fps
float32 max_fps

# GPU metrics
float32 gpu_utilization_percent
float32 gpu_memory_used_mb
float32 gpu_memory_total_mb

# CPU metrics
float32 cpu_utilization_percent
uint64 memory_used_mb

# Frame statistics
uint64 total_frames_processed
uint64 dropped_frames
