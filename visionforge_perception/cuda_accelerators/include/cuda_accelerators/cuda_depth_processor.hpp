/**
 * @file cuda_depth_processor.hpp
 * @brief CUDA-accelerated depth image processing
 * @author VisionForge Team
 */

#ifndef VISIONFORGE_CUDA_DEPTH_PROCESSOR_HPP
#define VISIONFORGE_CUDA_DEPTH_PROCESSOR_HPP

#include <vector>
#include <cuda_runtime.h>

namespace visionforge {
namespace cuda {

/**
 * @brief CUDA-accelerated depth image processor
 */
class CudaDepthProcessor {
public:
    /**
     * @brief Constructor
     * @param max_width Maximum image width
     * @param max_height Maximum image height
     */
    CudaDepthProcessor(int max_width = 1920, int max_height = 1080);

    /**
     * @brief Destructor
     */
    ~CudaDepthProcessor();

    /**
     * @brief Bilateral filter for depth image denoising
     * @param depth Input depth image
     * @param width Image width
     * @param height Image height
     * @param sigma_space Spatial sigma
     * @param sigma_depth Depth sigma
     * @param kernel_size Filter kernel size
     * @return Filtered depth image
     */
    std::vector<float> bilateralFilter(
        const uint16_t* depth,
        int width,
        int height,
        float sigma_space = 3.0f,
        float sigma_depth = 0.03f,
        int kernel_size = 5
    );

    /**
     * @brief Inpaint missing depth values
     * @param depth Input depth image with holes
     * @param width Image width
     * @param height Image height
     * @param max_hole_size Maximum hole size to fill (pixels)
     * @return Inpainted depth image
     */
    std::vector<float> inpaintDepth(
        const uint16_t* depth,
        int width,
        int height,
        int max_hole_size = 10
    );

    /**
     * @brief Compute depth gradients
     * @param depth Input depth image
     * @param width Image width
     * @param height Image height
     * @param gradient_x Output X gradients
     * @param gradient_y Output Y gradients
     */
    void computeGradients(
        const uint16_t* depth,
        int width,
        int height,
        std::vector<float>& gradient_x,
        std::vector<float>& gradient_y
    );

    /**
     * @brief Edge-aware upsampling of depth image
     * @param depth_low_res Low resolution depth
     * @param rgb_high_res High resolution RGB guide image
     * @param width_low Low resolution width
     * @param height_low Low resolution height
     * @param width_high High resolution width
     * @param height_high High resolution height
     * @return Upsampled depth image
     */
    std::vector<float> guidedUpsample(
        const uint16_t* depth_low_res,
        const unsigned char* rgb_high_res,
        int width_low, int height_low,
        int width_high, int height_high
    );

    /**
     * @brief Temporal averaging for depth stability
     * @param depth_frames Multiple consecutive depth frames
     * @param num_frames Number of frames
     * @param width Image width
     * @param height Image height
     * @return Temporally averaged depth
     */
    std::vector<float> temporalAverage(
        const std::vector<const uint16_t*>& depth_frames,
        int num_frames,
        int width,
        int height
    );

private:
    int max_width_;
    int max_height_;

    // Device memory
    uint16_t* d_depth_in_;
    float* d_depth_out_;
    float* d_gradient_x_;
    float* d_gradient_y_;
    unsigned char* d_rgb_;
    float* d_temp_buffer_;

    void allocateMemory();
    void freeMemory();
};

} // namespace cuda
} // namespace visionforge

#endif // VISIONFORGE_CUDA_DEPTH_PROCESSOR_HPP
