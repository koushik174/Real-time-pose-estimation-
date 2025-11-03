/**
 * @file cuda_nms.hpp
 * @brief CUDA-accelerated Non-Maximum Suppression (NMS)
 * @author VisionForge Team
 */

#ifndef VISIONFORGE_CUDA_NMS_HPP
#define VISIONFORGE_CUDA_NMS_HPP

#include <vector>
#include <cuda_runtime.h>

namespace visionforge {
namespace cuda {

/**
 * @brief Bounding box structure for NMS
 */
struct BoundingBox {
    float x_min;
    float y_min;
    float x_max;
    float y_max;
    float confidence;
    int class_id;
    int track_id;
};

/**
 * @brief CUDA-accelerated NMS implementation
 */
class CudaNMS {
public:
    /**
     * @brief Constructor
     * @param max_detections Maximum number of detections to process
     */
    explicit CudaNMS(int max_detections = 1000);

    /**
     * @brief Destructor
     */
    ~CudaNMS();

    /**
     * @brief Perform NMS on bounding boxes
     * @param boxes Input bounding boxes
     * @param iou_threshold IoU threshold for suppression
     * @param score_threshold Minimum confidence score
     * @return Indices of boxes to keep
     */
    std::vector<int> apply(
        const std::vector<BoundingBox>& boxes,
        float iou_threshold = 0.45f,
        float score_threshold = 0.25f
    );

    /**
     * @brief Perform class-agnostic NMS
     * @param boxes Input bounding boxes
     * @param iou_threshold IoU threshold
     * @return Indices of boxes to keep
     */
    std::vector<int> applyClassAgnostic(
        const std::vector<BoundingBox>& boxes,
        float iou_threshold = 0.45f
    );

private:
    int max_detections_;
    float* d_boxes_;           // Device memory for boxes
    int* d_keep_flags_;        // Device memory for keep flags
    float* d_iou_matrix_;      // Device memory for IoU matrix

    void allocateMemory();
    void freeMemory();
};

} // namespace cuda
} // namespace visionforge

#endif // VISIONFORGE_CUDA_NMS_HPP
