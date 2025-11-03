/**
 * @file depth_processing_kernel.cu
 * @brief CUDA kernels for depth image processing
 * @author VisionForge Team
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

namespace visionforge {
namespace cuda {

/**
 * @brief Bilateral filter for depth images
 */
__global__ void bilateralFilterKernel(
    const uint16_t* depth_in,
    float* depth_out,
    int width,
    int height,
    float sigma_space,
    float sigma_depth,
    int kernel_size
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    uint16_t center_depth = depth_in[idx];

    if (center_depth == 0) {
        depth_out[idx] = 0.0f;
        return;
    }

    float center_depth_m = center_depth * 0.001f;
    int half_kernel = kernel_size / 2;

    float sum = 0.0f;
    float weight_sum = 0.0f;

    // Gaussian filter constants
    float sigma_space_sq = 2.0f * sigma_space * sigma_space;
    float sigma_depth_sq = 2.0f * sigma_depth * sigma_depth;

    for (int ky = -half_kernel; ky <= half_kernel; ky++) {
        for (int kx = -half_kernel; kx <= half_kernel; kx++) {
            int nx = x + kx;
            int ny = y + ky;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            int nidx = ny * width + nx;
            uint16_t neighbor_depth = depth_in[nidx];

            if (neighbor_depth == 0) continue;

            float neighbor_depth_m = neighbor_depth * 0.001f;

            // Spatial weight
            float spatial_dist_sq = kx * kx + ky * ky;
            float spatial_weight = expf(-spatial_dist_sq / sigma_space_sq);

            // Depth weight
            float depth_diff = center_depth_m - neighbor_depth_m;
            float depth_weight = expf(-(depth_diff * depth_diff) / sigma_depth_sq);

            float weight = spatial_weight * depth_weight;

            sum += neighbor_depth_m * weight;
            weight_sum += weight;
        }
    }

    depth_out[idx] = (weight_sum > 0.0f) ? (sum / weight_sum) : center_depth_m;
}

/**
 * @brief Depth inpainting using nearest neighbor interpolation
 */
__global__ void inpaintDepthKernel(
    const uint16_t* depth_in,
    float* depth_out,
    int width,
    int height,
    int max_hole_size
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    uint16_t depth = depth_in[idx];

    if (depth > 0) {
        depth_out[idx] = depth * 0.001f;
        return;
    }

    // Find nearest valid depth within search radius
    float sum = 0.0f;
    int count = 0;

    for (int r = 1; r <= max_hole_size; r++) {
        for (int dy = -r; dy <= r; dy++) {
            for (int dx = -r; dx <= r; dx++) {
                if (abs(dx) != r && abs(dy) != r) continue;

                int nx = x + dx;
                int ny = y + dy;

                if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

                int nidx = ny * width + nx;
                uint16_t neighbor_depth = depth_in[nidx];

                if (neighbor_depth > 0) {
                    float dist = sqrtf(dx * dx + dy * dy);
                    float weight = 1.0f / (1.0f + dist);
                    sum += neighbor_depth * 0.001f * weight;
                    count++;
                }
            }
        }

        if (count > 0) {
            depth_out[idx] = sum / count;
            return;
        }
    }

    depth_out[idx] = 0.0f;
}

/**
 * @brief Compute depth gradients (Sobel)
 */
__global__ void computeGradientsKernel(
    const uint16_t* depth,
    float* gradient_x,
    float* gradient_y,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        if (x < width && y < height) {
            int idx = y * width + x;
            gradient_x[idx] = 0.0f;
            gradient_y[idx] = 0.0f;
        }
        return;
    }

    int idx = y * width + x;

    // Sobel operators
    // Gx = [-1 0 1; -2 0 2; -1 0 1]
    // Gy = [-1 -2 -1; 0 0 0; 1 2 1]

    auto getDepth = [&](int dx, int dy) -> float {
        int nidx = (y + dy) * width + (x + dx);
        uint16_t d = depth[nidx];
        return (d > 0) ? (d * 0.001f) : 0.0f;
    };

    float gx = -1 * getDepth(-1, -1) + 0 * getDepth(0, -1) + 1 * getDepth(1, -1)
             + -2 * getDepth(-1,  0) + 0 * getDepth(0,  0) + 2 * getDepth(1,  0)
             + -1 * getDepth(-1,  1) + 0 * getDepth(0,  1) + 1 * getDepth(1,  1);

    float gy = -1 * getDepth(-1, -1) + -2 * getDepth(0, -1) + -1 * getDepth(1, -1)
             +  0 * getDepth(-1,  0) +  0 * getDepth(0,  0) +  0 * getDepth(1,  0)
             +  1 * getDepth(-1,  1) +  2 * getDepth(0,  1) +  1 * getDepth(1,  1);

    gradient_x[idx] = gx;
    gradient_y[idx] = gy;
}

/**
 * @brief Edge-aware depth upsampling using RGB guidance
 */
__global__ void guidedUpsampleKernel(
    const uint16_t* depth_low,
    const unsigned char* rgb_high,
    float* depth_high,
    int width_low, int height_low,
    int width_high, int height_high
) {
    int x_high = blockIdx.x * blockDim.x + threadIdx.x;
    int y_high = blockIdx.y * blockDim.y + threadIdx.y;

    if (x_high >= width_high || y_high >= height_high) return;

    // Map to low-res coordinates
    float x_low_f = x_high * (float)width_low / width_high;
    float y_low_f = y_high * (float)height_low / height_high;

    int x_low = (int)x_low_f;
    int y_low = (int)y_low_f;

    if (x_low >= width_low - 1 || y_low >= height_low - 1) {
        depth_high[y_high * width_high + x_high] = 0.0f;
        return;
    }

    // Bilinear interpolation with edge-awareness
    float fx = x_low_f - x_low;
    float fy = y_low_f - y_low;

    // Get 4 neighboring depth values
    auto getDepthLow = [&](int dx, int dy) -> float {
        int idx = (y_low + dy) * width_low + (x_low + dx);
        uint16_t d = depth_low[idx];
        return (d > 0) ? (d * 0.001f) : 0.0f;
    };

    float d00 = getDepthLow(0, 0);
    float d10 = getDepthLow(1, 0);
    float d01 = getDepthLow(0, 1);
    float d11 = getDepthLow(1, 1);

    // Get RGB at high-res position
    int rgb_idx = (y_high * width_high + x_high) * 3;
    float r_center = rgb_high[rgb_idx + 0] / 255.0f;
    float g_center = rgb_high[rgb_idx + 1] / 255.0f;
    float b_center = rgb_high[rgb_idx + 2] / 255.0f;

    // Compute RGB similarity weights
    auto getRGBWeight = [&](int x, int y) -> float {
        if (x < 0 || x >= width_high || y < 0 || y >= height_high) return 0.0f;

        int idx = (y * width_high + x) * 3;
        float r = rgb_high[idx + 0] / 255.0f;
        float g = rgb_high[idx + 1] / 255.0f;
        float b = rgb_high[idx + 2] / 255.0f;

        float dr = r - r_center;
        float dg = g - g_center;
        float db = b - b_center;
        float color_dist = sqrtf(dr*dr + dg*dg + db*db);

        return expf(-color_dist * 10.0f);
    };

    float w00 = (1 - fx) * (1 - fy) * getRGBWeight(x_high, y_high);
    float w10 = fx * (1 - fy) * getRGBWeight(x_high + 1, y_high);
    float w01 = (1 - fx) * fy * getRGBWeight(x_high, y_high + 1);
    float w11 = fx * fy * getRGBWeight(x_high + 1, y_high + 1);

    float weight_sum = w00 + w10 + w01 + w11;

    if (weight_sum > 0.0f) {
        float depth_interp = (d00 * w00 + d10 * w10 + d01 * w01 + d11 * w11) / weight_sum;
        depth_high[y_high * width_high + x_high] = depth_interp;
    } else {
        depth_high[y_high * width_high + x_high] = 0.0f;
    }
}

/**
 * @brief Temporal averaging of depth frames
 */
__global__ void temporalAverageKernel(
    const uint16_t** depth_frames,
    float* depth_out,
    int num_frames,
    int width,
    int height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    float sum = 0.0f;
    int valid_count = 0;

    for (int f = 0; f < num_frames; f++) {
        uint16_t depth = depth_frames[f][idx];
        if (depth > 0) {
            sum += depth * 0.001f;
            valid_count++;
        }
    }

    depth_out[idx] = (valid_count > 0) ? (sum / valid_count) : 0.0f;
}

// Export kernel launchers
extern "C" {

void launchBilateralFilter(
    const uint16_t* d_depth_in,
    float* d_depth_out,
    int width, int height,
    float sigma_space, float sigma_depth,
    int kernel_size,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    bilateralFilterKernel<<<blocks, threads, 0, stream>>>(
        d_depth_in, d_depth_out, width, height,
        sigma_space, sigma_depth, kernel_size
    );
}

void launchInpaintDepth(
    const uint16_t* d_depth_in,
    float* d_depth_out,
    int width, int height,
    int max_hole_size,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    inpaintDepthKernel<<<blocks, threads, 0, stream>>>(
        d_depth_in, d_depth_out, width, height, max_hole_size
    );
}

void launchComputeGradients(
    const uint16_t* d_depth,
    float* d_gradient_x,
    float* d_gradient_y,
    int width, int height,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    computeGradientsKernel<<<blocks, threads, 0, stream>>>(
        d_depth, d_gradient_x, d_gradient_y, width, height
    );
}

void launchGuidedUpsample(
    const uint16_t* d_depth_low,
    const unsigned char* d_rgb_high,
    float* d_depth_high,
    int width_low, int height_low,
    int width_high, int height_high,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width_high + threads.x - 1) / threads.x,
        (height_high + threads.y - 1) / threads.y
    );

    guidedUpsampleKernel<<<blocks, threads, 0, stream>>>(
        d_depth_low, d_rgb_high, d_depth_high,
        width_low, height_low, width_high, height_high
    );
}

} // extern "C"

} // namespace cuda
} // namespace visionforge
