/**
 * @file cuda_feature_extractor.hpp
 * @brief CUDA-accelerated feature extraction
 * @author VisionForge Team
 */

#ifndef VISIONFORGE_CUDA_FEATURE_EXTRACTOR_HPP
#define VISIONFORGE_CUDA_FEATURE_EXTRACTOR_HPP

#include <vector>
#include <cuda_runtime.h>

namespace visionforge {
namespace cuda {

/**
 * @brief Feature descriptor structure
 */
struct FeatureDescriptor {
    float x, y;              // 2D position
    float scale;             // Scale
    float orientation;       // Orientation in radians
    float descriptor[128];   // Feature descriptor vector
};

/**
 * @brief CUDA-accelerated feature extractor
 */
class CudaFeatureExtractor {
public:
    /**
     * @brief Constructor
     * @param max_features Maximum number of features to extract
     */
    explicit CudaFeatureExtractor(int max_features = 5000);

    /**
     * @brief Destructor
     */
    ~CudaFeatureExtractor();

    /**
     * @brief Extract ORB features
     * @param image Input grayscale image
     * @param width Image width
     * @param height Image height
     * @param num_features Number of features to extract
     * @return Extracted features
     */
    std::vector<FeatureDescriptor> extractORB(
        const unsigned char* image,
        int width,
        int height,
        int num_features = 1000
    );

    /**
     * @brief Extract SIFT-like features
     * @param image Input grayscale image
     * @param width Image width
     * @param height Image height
     * @param num_octaves Number of octaves
     * @param num_scales Scales per octave
     * @return Extracted features
     */
    std::vector<FeatureDescriptor> extractSIFT(
        const unsigned char* image,
        int width,
        int height,
        int num_octaves = 4,
        int num_scales = 3
    );

    /**
     * @brief Match features between two images using brute force
     * @param features1 Features from first image
     * @param features2 Features from second image
     * @param max_distance Maximum descriptor distance
     * @return Pairs of matched feature indices
     */
    std::vector<std::pair<int, int>> matchFeatures(
        const std::vector<FeatureDescriptor>& features1,
        const std::vector<FeatureDescriptor>& features2,
        float max_distance = 0.7f
    );

    /**
     * @brief Compute image pyramid
     * @param image Input image
     * @param width Image width
     * @param height Image height
     * @param num_levels Number of pyramid levels
     * @param scale_factor Scale factor between levels
     * @return Image pyramid (flattened)
     */
    std::vector<unsigned char> computePyramid(
        const unsigned char* image,
        int width,
        int height,
        int num_levels = 4,
        float scale_factor = 0.5f
    );

private:
    int max_features_;

    // Device memory
    unsigned char* d_image_;
    float* d_pyramid_;
    FeatureDescriptor* d_features_;
    float* d_descriptors_;
    int* d_keypoints_;

    void allocateMemory();
    void freeMemory();
};

} // namespace cuda
} // namespace visionforge

#endif // VISIONFORGE_CUDA_FEATURE_EXTRACTOR_HPP
