/**
 * @file feature_extraction_kernel.cu
 * @brief CUDA kernels for feature extraction acceleration
 * @author VisionForge Team
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

namespace visionforge {
namespace cuda {

/**
 * @brief Harris corner detection
 */
__global__ void harrisCornerKernel(
    const unsigned char* image,
    float* corner_response,
    int width,
    int height,
    float k
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        if (x < width && y < height) {
            corner_response[y * width + x] = 0.0f;
        }
        return;
    }

    // Compute image gradients (Sobel)
    auto getPixel = [&](int dx, int dy) -> float {
        return image[(y + dy) * width + (x + dx)] / 255.0f;
    };

    float gx = -1 * getPixel(-1, -1) + 0 * getPixel(0, -1) + 1 * getPixel(1, -1)
             + -2 * getPixel(-1,  0) + 0 * getPixel(0,  0) + 2 * getPixel(1,  0)
             + -1 * getPixel(-1,  1) + 0 * getPixel(0,  1) + 1 * getPixel(1,  1);

    float gy = -1 * getPixel(-1, -1) + -2 * getPixel(0, -1) + -1 * getPixel(1, -1)
             +  0 * getPixel(-1,  0) +  0 * getPixel(0,  0) +  0 * getPixel(1,  0)
             +  1 * getPixel(-1,  1) +  2 * getPixel(0,  1) +  1 * getPixel(1,  1);

    // Compute structure tensor elements
    float Ixx = gx * gx;
    float Iyy = gy * gy;
    float Ixy = gx * gy;

    // Compute Harris response: det(M) - k * trace(M)^2
    float det = Ixx * Iyy - Ixy * Ixy;
    float trace = Ixx + Iyy;
    float response = det - k * trace * trace;

    corner_response[y * width + x] = response;
}

/**
 * @brief Non-maximum suppression for features
 */
__global__ void nmsFeatureKernel(
    const float* scores,
    unsigned char* mask,
    int width,
    int height,
    int window_size
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    float center_score = scores[idx];

    if (center_score <= 0) {
        mask[idx] = 0;
        return;
    }

    int half_window = window_size / 2;

    // Check if this is a local maximum
    for (int dy = -half_window; dy <= half_window; dy++) {
        for (int dx = -half_window; dx <= half_window; dx++) {
            if (dx == 0 && dy == 0) continue;

            int nx = x + dx;
            int ny = y + dy;

            if (nx < 0 || nx >= width || ny < 0 || ny >= height) continue;

            int nidx = ny * width + nx;
            if (scores[nidx] > center_score) {
                mask[idx] = 0;
                return;
            }
        }
    }

    mask[idx] = 1;
}

/**
 * @brief ORB descriptor extraction
 */
__global__ void orbDescriptorKernel(
    const unsigned char* image,
    const float* keypoints,  // [N, 4] (x, y, scale, orientation)
    unsigned char* descriptors,  // [N, 32] (256 bits = 32 bytes)
    int num_keypoints,
    int width,
    int height
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= num_keypoints) return;

    float x = keypoints[idx * 4 + 0];
    float y = keypoints[idx * 4 + 1];
    float scale = keypoints[idx * 4 + 2];
    float angle = keypoints[idx * 4 + 3];

    // Simplified ORB pattern (normally 256 pairs)
    const int num_pairs = 256;

    // Compute rotation matrix
    float cos_angle = cosf(angle);
    float sin_angle = sinf(angle);

    unsigned char* desc = &descriptors[idx * 32];

    for (int i = 0; i < 32; i++) {
        desc[i] = 0;
    }

    for (int pair = 0; pair < num_pairs; pair++) {
        // ORB pattern points (simplified)
        float px1 = ((pair % 16) - 8) * scale;
        float py1 = ((pair / 16) - 8) * scale;
        float px2 = ((255 - pair) % 16 - 8) * scale;
        float py2 = ((255 - pair) / 16 - 8) * scale;

        // Rotate points
        float rx1 = px1 * cos_angle - py1 * sin_angle;
        float ry1 = px1 * sin_angle + py1 * cos_angle;
        float rx2 = px2 * cos_angle - py2 * sin_angle;
        float ry2 = px2 * sin_angle + py2 * cos_angle;

        // Sample image
        int sx1 = (int)(x + rx1);
        int sy1 = (int)(y + ry1);
        int sx2 = (int)(x + rx2);
        int sy2 = (int)(y + ry2);

        if (sx1 < 0 || sx1 >= width || sy1 < 0 || sy1 >= height ||
            sx2 < 0 || sx2 >= width || sy2 < 0 || sy2 >= height) {
            continue;
        }

        unsigned char val1 = image[sy1 * width + sx1];
        unsigned char val2 = image[sy2 * width + sx2];

        // Set bit in descriptor
        if (val1 < val2) {
            int byte_idx = pair / 8;
            int bit_idx = pair % 8;
            desc[byte_idx] |= (1 << bit_idx);
        }
    }
}

/**
 * @brief Gaussian pyramid construction
 */
__global__ void gaussianPyramidKernel(
    const unsigned char* input,
    unsigned char* output,
    int in_width,
    int in_height,
    int out_width,
    int out_height
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= out_width || y >= out_height) return;

    // Map to input coordinates
    float sx = x * 2.0f;
    float sy = y * 2.0f;

    // 5x5 Gaussian kernel (simplified)
    const float kernel[5][5] = {
        {1, 4, 6, 4, 1},
        {4, 16, 24, 16, 4},
        {6, 24, 36, 24, 6},
        {4, 16, 24, 16, 4},
        {1, 4, 6, 4, 1}
    };

    float sum = 0.0f;
    float weight_sum = 0.0f;

    for (int ky = -2; ky <= 2; ky++) {
        for (int kx = -2; kx <= 2; kx++) {
            int ix = (int)(sx + kx);
            int iy = (int)(sy + ky);

            if (ix >= 0 && ix < in_width && iy >= 0 && iy < in_height) {
                float weight = kernel[ky + 2][kx + 2];
                sum += input[iy * in_width + ix] * weight;
                weight_sum += weight;
            }
        }
    }

    output[y * out_width + x] = (unsigned char)(sum / weight_sum);
}

/**
 * @brief Hamming distance for ORB descriptor matching
 */
__global__ void hammingDistanceKernel(
    const unsigned char* descriptors1,
    const unsigned char* descriptors2,
    int* distances,
    int num_desc1,
    int num_desc2
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i >= num_desc1 || j >= num_desc2) return;

    const unsigned char* desc1 = &descriptors1[i * 32];
    const unsigned char* desc2 = &descriptors2[j * 32];

    int distance = 0;

    // Compute Hamming distance (popcount of XOR)
    for (int k = 0; k < 32; k++) {
        unsigned char xor_byte = desc1[k] ^ desc2[k];

        // Count bits (Brian Kernighan's algorithm)
        while (xor_byte) {
            xor_byte &= xor_byte - 1;
            distance++;
        }
    }

    distances[i * num_desc2 + j] = distance;
}

/**
 * @brief Bilateral grid for fast edge-preserving filtering
 */
__global__ void bilateralGridKernel(
    const unsigned char* image,
    float* grid,
    int width,
    int height,
    int grid_width,
    int grid_height,
    int grid_depth,
    float spatial_sigma,
    float range_sigma
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    unsigned char intensity = image[y * width + x];

    // Map to grid coordinates
    int gx = (int)((x / spatial_sigma) * grid_width / width);
    int gy = (int)((y / spatial_sigma) * grid_height / height);
    int gz = (int)((intensity / range_sigma) * grid_depth / 256);

    gx = min(max(gx, 0), grid_width - 1);
    gy = min(max(gy, 0), grid_height - 1);
    gz = min(max(gz, 0), grid_depth - 1);

    int grid_idx = (gz * grid_height + gy) * grid_width + gx;

    atomicAdd(&grid[grid_idx * 2 + 0], intensity);
    atomicAdd(&grid[grid_idx * 2 + 1], 1.0f);
}

// Export kernel launchers
extern "C" {

void launchHarrisCorner(
    const unsigned char* d_image,
    float* d_corner_response,
    int width, int height,
    float k,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    harrisCornerKernel<<<blocks, threads, 0, stream>>>(
        d_image, d_corner_response, width, height, k
    );
}

void launchNMSFeature(
    const float* d_scores,
    unsigned char* d_mask,
    int width, int height,
    int window_size,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    nmsFeatureKernel<<<blocks, threads, 0, stream>>>(
        d_scores, d_mask, width, height, window_size
    );
}

void launchORBDescriptor(
    const unsigned char* d_image,
    const float* d_keypoints,
    unsigned char* d_descriptors,
    int num_keypoints,
    int width, int height,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_keypoints + threads - 1) / threads;

    orbDescriptorKernel<<<blocks, threads, 0, stream>>>(
        d_image, d_keypoints, d_descriptors, num_keypoints, width, height
    );
}

void launchGaussianPyramid(
    const unsigned char* d_input,
    unsigned char* d_output,
    int in_width, int in_height,
    int out_width, int out_height,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (out_width + threads.x - 1) / threads.x,
        (out_height + threads.y - 1) / threads.y
    );

    gaussianPyramidKernel<<<blocks, threads, 0, stream>>>(
        d_input, d_output, in_width, in_height, out_width, out_height
    );
}

} // extern "C"

} // namespace cuda
} // namespace visionforge
