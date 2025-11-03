/**
 * @file yolov8_tensorrt.hpp
 * @brief YOLOv8 TensorRT inference engine
 * @author VisionForge Team
 */

#ifndef VISIONFORGE_YOLOV8_TENSORRT_HPP
#define VISIONFORGE_YOLOV8_TENSORRT_HPP

#include <string>
#include <vector>
#include <memory>
#include <opencv2/opencv.hpp>

// Forward declarations for TensorRT
namespace nvinfer1 {
    class ICudaEngine;
    class IExecutionContext;
    class IRuntime;
}

namespace visionforge {
namespace perception {

/**
 * @brief Detection result structure
 */
struct Detection {
    float x_min, y_min, x_max, y_max;
    float confidence;
    int class_id;
    std::string class_name;
};

/**
 * @brief YOLOv8 TensorRT inference engine
 */
class YOLOv8TensorRT {
public:
    /**
     * @brief Constructor
     * @param model_path Path to TensorRT engine file or ONNX model
     * @param class_names List of class names
     * @param use_fp16 Use FP16 precision (default: true)
     */
    YOLOv8TensorRT(
        const std::string& model_path,
        const std::vector<std::string>& class_names,
        bool use_fp16 = true
    );

    /**
     * @brief Destructor
     */
    ~YOLOv8TensorRT();

    /**
     * @brief Initialize the inference engine
     * @return True if successful
     */
    bool initialize();

    /**
     * @brief Perform inference on an image
     * @param image Input image (BGR format)
     * @param conf_threshold Confidence threshold
     * @param iou_threshold IoU threshold for NMS
     * @return Detection results
     */
    std::vector<Detection> infer(
        const cv::Mat& image,
        float conf_threshold = 0.25f,
        float iou_threshold = 0.45f
    );

    /**
     * @brief Batch inference
     * @param images Vector of input images
     * @param conf_threshold Confidence threshold
     * @param iou_threshold IoU threshold for NMS
     * @return Vector of detection results for each image
     */
    std::vector<std::vector<Detection>> inferBatch(
        const std::vector<cv::Mat>& images,
        float conf_threshold = 0.25f,
        float iou_threshold = 0.45f
    );

    /**
     * @brief Get input dimensions
     * @return Pair of (width, height)
     */
    std::pair<int, int> getInputSize() const {
        return {input_width_, input_height_};
    }

    /**
     * @brief Get number of classes
     */
    int getNumClasses() const {
        return num_classes_;
    }

    /**
     * @brief Get last inference time in milliseconds
     */
    float getLastInferenceTime() const {
        return last_inference_time_ms_;
    }

    /**
     * @brief Save engine to file
     * @param output_path Path to save the engine
     * @return True if successful
     */
    bool saveEngine(const std::string& output_path);

    /**
     * @brief Check if engine is initialized
     */
    bool isInitialized() const {
        return initialized_;
    }

private:
    // Model configuration
    std::string model_path_;
    std::vector<std::string> class_names_;
    bool use_fp16_;
    int input_width_;
    int input_height_;
    int num_classes_;
    int max_batch_size_;

    // TensorRT components
    nvinfer1::IRuntime* runtime_;
    nvinfer1::ICudaEngine* engine_;
    nvinfer1::IExecutionContext* context_;

    // CUDA resources
    void** buffers_;
    cudaStream_t stream_;

    // Performance tracking
    float last_inference_time_ms_;
    bool initialized_;

    /**
     * @brief Build engine from ONNX model
     * @return True if successful
     */
    bool buildEngineFromONNX();

    /**
     * @brief Load engine from file
     * @return True if successful
     */
    bool loadEngine();

    /**
     * @brief Allocate GPU buffers
     */
    void allocateBuffers();

    /**
     * @brief Free GPU buffers
     */
    void freeBuffers();

    /**
     * @brief Preprocess image for inference
     * @param image Input image
     * @param input_buffer Output buffer
     */
    void preprocessImage(const cv::Mat& image, float* input_buffer);

    /**
     * @brief Postprocess inference outputs
     * @param output_buffer Output buffer from inference
     * @param conf_threshold Confidence threshold
     * @param iou_threshold IoU threshold for NMS
     * @param scale_x X scale factor for bounding boxes
     * @param scale_y Y scale factor for bounding boxes
     * @return Detection results
     */
    std::vector<Detection> postprocess(
        const float* output_buffer,
        float conf_threshold,
        float iou_threshold,
        float scale_x,
        float scale_y
    );

    /**
     * @brief Apply NMS to detections
     * @param detections Input detections
     * @param iou_threshold IoU threshold
     * @return Filtered detections
     */
    std::vector<Detection> applyNMS(
        std::vector<Detection>& detections,
        float iou_threshold
    );

    /**
     * @brief Compute IoU between two boxes
     */
    static float computeIoU(const Detection& a, const Detection& b);
};

/**
 * @brief TensorRT logger
 */
class TensorRTLogger {
public:
    static TensorRTLogger& getInstance();

    void log(int severity, const char* msg);

private:
    TensorRTLogger() = default;
};

} // namespace perception
} // namespace visionforge

#endif // VISIONFORGE_YOLOV8_TENSORRT_HPP
