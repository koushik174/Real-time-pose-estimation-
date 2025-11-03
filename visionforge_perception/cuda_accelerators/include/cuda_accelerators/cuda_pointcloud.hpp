/**
 * @file cuda_pointcloud.hpp
 * @brief CUDA-accelerated point cloud preprocessing
 * @author VisionForge Team
 */

#ifndef VISIONFORGE_CUDA_POINTCLOUD_HPP
#define VISIONFORGE_CUDA_POINTCLOUD_HPP

#include <vector>
#include <cuda_runtime.h>

namespace visionforge {
namespace cuda {

/**
 * @brief 3D point structure
 */
struct Point3D {
    float x, y, z;
    float r, g, b;  // Color information
    float nx, ny, nz;  // Normal vector
};

/**
 * @brief CUDA-accelerated point cloud processor
 */
class CudaPointCloudProcessor {
public:
    /**
     * @brief Constructor
     * @param max_points Maximum number of points to process
     */
    explicit CudaPointCloudProcessor(int max_points = 1024 * 1024);

    /**
     * @brief Destructor
     */
    ~CudaPointCloudProcessor();

    /**
     * @brief Generate point cloud from RGB-D images
     * @param rgb RGB image data (H x W x 3)
     * @param depth Depth image data (H x W)
     * @param width Image width
     * @param height Image height
     * @param fx Focal length X
     * @param fy Focal length Y
     * @param cx Principal point X
     * @param cy Principal point Y
     * @param depth_scale Depth scale factor
     * @return Point cloud
     */
    std::vector<Point3D> rgbdToPointCloud(
        const unsigned char* rgb,
        const uint16_t* depth,
        int width,
        int height,
        float fx, float fy,
        float cx, float cy,
        float depth_scale = 0.001f
    );

    /**
     * @brief Downsample point cloud using voxel grid
     * @param points Input point cloud
     * @param voxel_size Voxel size in meters
     * @return Downsampled point cloud
     */
    std::vector<Point3D> voxelDownsample(
        const std::vector<Point3D>& points,
        float voxel_size = 0.01f
    );

    /**
     * @brief Compute normals for point cloud
     * @param points Input point cloud
     * @param k_neighbors Number of neighbors for normal estimation
     * @return Point cloud with normals
     */
    std::vector<Point3D> computeNormals(
        const std::vector<Point3D>& points,
        int k_neighbors = 30
    );

    /**
     * @brief Remove outliers using statistical filter
     * @param points Input point cloud
     * @param k_neighbors Number of neighbors
     * @param std_dev_multiplier Standard deviation multiplier
     * @return Filtered point cloud
     */
    std::vector<Point3D> removeOutliers(
        const std::vector<Point3D>& points,
        int k_neighbors = 50,
        float std_dev_multiplier = 1.0f
    );

    /**
     * @brief Crop point cloud to bounding box
     * @param points Input point cloud
     * @param min_bounds Minimum bounds (x, y, z)
     * @param max_bounds Maximum bounds (x, y, z)
     * @return Cropped point cloud
     */
    std::vector<Point3D> cropToBox(
        const std::vector<Point3D>& points,
        const float min_bounds[3],
        const float max_bounds[3]
    );

private:
    int max_points_;

    // Device memory
    float* d_rgb_;
    uint16_t* d_depth_;
    Point3D* d_points_;
    float* d_voxel_grid_;
    int* d_voxel_indices_;

    void allocateMemory();
    void freeMemory();
};

} // namespace cuda
} // namespace visionforge

#endif // VISIONFORGE_CUDA_POINTCLOUD_HPP
