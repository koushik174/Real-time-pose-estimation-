/**
 * @file nms_kernel.cu
 * @brief CUDA kernels for Non-Maximum Suppression
 * @author VisionForge Team
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

namespace visionforge {
namespace cuda {

/**
 * @brief Compute IoU between two boxes
 */
__device__ inline float computeIoU(
    float x1_min, float y1_min, float x1_max, float y1_max,
    float x2_min, float y2_min, float x2_max, float y2_max
) {
    // Compute intersection area
    float inter_x_min = fmaxf(x1_min, x2_min);
    float inter_y_min = fmaxf(y1_min, y2_min);
    float inter_x_max = fminf(x1_max, x2_max);
    float inter_y_max = fminf(y1_max, y2_max);

    float inter_width = fmaxf(0.0f, inter_x_max - inter_x_min);
    float inter_height = fmaxf(0.0f, inter_y_max - inter_y_min);
    float inter_area = inter_width * inter_height;

    // Compute union area
    float area1 = (x1_max - x1_min) * (y1_max - y1_min);
    float area2 = (x2_max - x2_min) * (y2_max - y2_min);
    float union_area = area1 + area2 - inter_area;

    return (union_area > 0.0f) ? (inter_area / union_area) : 0.0f;
}

/**
 * @brief NMS kernel - marks boxes to suppress
 */
__global__ void nmsKernel(
    const float* boxes,        // [N, 5] (x_min, y_min, x_max, y_max, score)
    const int* classes,        // [N] class IDs
    int* keep_flags,           // [N] output: 1 to keep, 0 to suppress
    int num_boxes,
    float iou_threshold,
    bool class_agnostic
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_boxes) return;

    // Skip if already suppressed
    if (keep_flags[i] == 0) return;

    float x1_min = boxes[i * 5 + 0];
    float y1_min = boxes[i * 5 + 1];
    float x1_max = boxes[i * 5 + 2];
    float y1_max = boxes[i * 5 + 3];
    float score1 = boxes[i * 5 + 4];
    int class1 = classes[i];

    // Check against all higher-scoring boxes
    for (int j = 0; j < i; j++) {
        if (keep_flags[j] == 0) continue;

        // Skip if different class and not class-agnostic
        if (!class_agnostic && classes[j] != class1) continue;

        float score2 = boxes[j * 5 + 4];

        // j comes before i in sorted order, so score2 >= score1
        if (score2 < score1) continue;

        float x2_min = boxes[j * 5 + 0];
        float y2_min = boxes[j * 5 + 1];
        float x2_max = boxes[j * 5 + 2];
        float y2_max = boxes[j * 5 + 3];

        float iou = computeIoU(x1_min, y1_min, x1_max, y1_max,
                               x2_min, y2_min, x2_max, y2_max);

        if (iou > iou_threshold) {
            keep_flags[i] = 0;
            return;
        }
    }
}

/**
 * @brief Sort boxes by score (descending) - helper kernel
 */
__global__ void sortBoxesByScore(
    const float* boxes_in,
    float* boxes_out,
    const int* indices,
    int num_boxes
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_boxes) return;

    int sorted_idx = indices[i];

    for (int j = 0; j < 5; j++) {
        boxes_out[i * 5 + j] = boxes_in[sorted_idx * 5 + j];
    }
}

/**
 * @brief Parallel IoU matrix computation
 */
__global__ void computeIoUMatrix(
    const float* boxes,     // [N, 5]
    float* iou_matrix,      // [N, N]
    int num_boxes
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_boxes || j >= num_boxes) return;

    // Only compute upper triangle (IoU is symmetric)
    if (i > j) return;

    float x1_min = boxes[i * 5 + 0];
    float y1_min = boxes[i * 5 + 1];
    float x1_max = boxes[i * 5 + 2];
    float y1_max = boxes[i * 5 + 3];

    float x2_min = boxes[j * 5 + 0];
    float y2_min = boxes[j * 5 + 1];
    float x2_max = boxes[j * 5 + 2];
    float y2_max = boxes[j * 5 + 3];

    float iou = computeIoU(x1_min, y1_min, x1_max, y1_max,
                           x2_min, y2_min, x2_max, y2_max);

    iou_matrix[i * num_boxes + j] = iou;
    iou_matrix[j * num_boxes + i] = iou;  // Symmetric
}

/**
 * @brief Fast NMS using shared memory for small batches
 */
__global__ void fastNMSKernel(
    const float* boxes,
    const int* classes,
    int* keep_flags,
    int num_boxes,
    float iou_threshold,
    bool class_agnostic
) {
    extern __shared__ float shared_boxes[];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    // Load boxes into shared memory
    if (i < num_boxes) {
        for (int j = 0; j < 5; j++) {
            shared_boxes[tid * 5 + j] = boxes[i * 5 + j];
        }
    }
    __syncthreads();

    if (i >= num_boxes || keep_flags[i] == 0) return;

    float x1_min = shared_boxes[tid * 5 + 0];
    float y1_min = shared_boxes[tid * 5 + 1];
    float x1_max = shared_boxes[tid * 5 + 2];
    float y1_max = shared_boxes[tid * 5 + 3];
    float score1 = shared_boxes[tid * 5 + 4];
    int class1 = classes[i];

    // Compare with all other boxes in this block
    for (int j = 0; j < blockDim.x && (blockIdx.x * blockDim.x + j) < num_boxes; j++) {
        int global_j = blockIdx.x * blockDim.x + j;
        if (global_j >= i || keep_flags[global_j] == 0) continue;
        if (!class_agnostic && classes[global_j] != class1) continue;

        float x2_min = shared_boxes[j * 5 + 0];
        float y2_min = shared_boxes[j * 5 + 1];
        float x2_max = shared_boxes[j * 5 + 2];
        float y2_max = shared_boxes[j * 5 + 3];
        float score2 = shared_boxes[j * 5 + 4];

        if (score2 < score1) continue;

        float iou = computeIoU(x1_min, y1_min, x1_max, y1_max,
                               x2_min, y2_min, x2_max, y2_max);

        if (iou > iou_threshold) {
            keep_flags[i] = 0;
            return;
        }
    }
}

// Export kernel launchers
extern "C" {

void launchNMSKernel(
    const float* d_boxes,
    const int* d_classes,
    int* d_keep_flags,
    int num_boxes,
    float iou_threshold,
    bool class_agnostic,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_boxes + threads - 1) / threads;

    nmsKernel<<<blocks, threads, 0, stream>>>(
        d_boxes, d_classes, d_keep_flags,
        num_boxes, iou_threshold, class_agnostic
    );
}

void launchFastNMSKernel(
    const float* d_boxes,
    const int* d_classes,
    int* d_keep_flags,
    int num_boxes,
    float iou_threshold,
    bool class_agnostic,
    cudaStream_t stream
) {
    int threads = 128;  // Limit for shared memory
    int blocks = (num_boxes + threads - 1) / threads;
    int shared_mem_size = threads * 5 * sizeof(float);

    fastNMSKernel<<<blocks, threads, shared_mem_size, stream>>>(
        d_boxes, d_classes, d_keep_flags,
        num_boxes, iou_threshold, class_agnostic
    );
}

void launchComputeIoUMatrix(
    const float* d_boxes,
    float* d_iou_matrix,
    int num_boxes,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (num_boxes + threads.x - 1) / threads.x,
        (num_boxes + threads.y - 1) / threads.y
    );

    computeIoUMatrix<<<blocks, threads, 0, stream>>>(
        d_boxes, d_iou_matrix, num_boxes
    );
}

} // extern "C"

} // namespace cuda
} // namespace visionforge
