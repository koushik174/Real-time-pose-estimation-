/**
 * @file pointcloud_kernel.cu
 * @brief CUDA kernels for point cloud processing
 * @author VisionForge Team
 */

#include <cuda_runtime.h>
#include <device_launch_parameters.h>
#include <cmath>

namespace visionforge {
namespace cuda {

/**
 * @brief Point structure for GPU
 */
struct Point3D_GPU {
    float x, y, z;
    float r, g, b;
    float nx, ny, nz;
};

/**
 * @brief Convert RGB-D to point cloud
 */
__global__ void rgbdToPointCloudKernel(
    const unsigned char* rgb,      // RGB image [H, W, 3]
    const uint16_t* depth,         // Depth image [H, W]
    Point3D_GPU* points,           // Output points
    int* valid_count,              // Number of valid points
    int width,
    int height,
    float fx, float fy,
    float cx, float cy,
    float depth_scale,
    float min_depth,
    float max_depth
) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;
    uint16_t d = depth[idx];

    // Skip invalid depth
    if (d == 0) return;

    float z = d * depth_scale;
    if (z < min_depth || z > max_depth) return;

    // Back-project to 3D
    float px = (x - cx) * z / fx;
    float py = (y - cy) * z / fy;
    float pz = z;

    // Get color
    int rgb_idx = idx * 3;
    unsigned char r = rgb[rgb_idx + 0];
    unsigned char g = rgb[rgb_idx + 1];
    unsigned char b = rgb[rgb_idx + 2];

    // Atomic add to get unique index
    int out_idx = atomicAdd(valid_count, 1);

    // Store point
    points[out_idx].x = px;
    points[out_idx].y = py;
    points[out_idx].z = pz;
    points[out_idx].r = r / 255.0f;
    points[out_idx].g = g / 255.0f;
    points[out_idx].b = b / 255.0f;
    points[out_idx].nx = 0.0f;
    points[out_idx].ny = 0.0f;
    points[out_idx].nz = 0.0f;
}

/**
 * @brief Voxel downsampling kernel
 */
__global__ void voxelDownsampleKernel(
    const Point3D_GPU* points_in,
    Point3D_GPU* points_out,
    int* voxel_indices,
    int* voxel_counts,
    int num_points,
    float voxel_size,
    float min_x, float min_y, float min_z,
    int grid_size_x, int grid_size_y, int grid_size_z
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_points) return;

    Point3D_GPU p = points_in[i];

    // Compute voxel index
    int vx = (int)((p.x - min_x) / voxel_size);
    int vy = (int)((p.y - min_y) / voxel_size);
    int vz = (int)((p.z - min_z) / voxel_size);

    if (vx < 0 || vx >= grid_size_x ||
        vy < 0 || vy >= grid_size_y ||
        vz < 0 || vz >= grid_size_z) {
        return;
    }

    int voxel_idx = vz * (grid_size_x * grid_size_y) + vy * grid_size_x + vx;

    // First point in this voxel wins
    int old = atomicCAS(&voxel_indices[voxel_idx], -1, i);

    if (old == -1) {
        // This is the first point in this voxel
        points_out[voxel_idx] = p;
        voxel_counts[voxel_idx] = 1;
    } else {
        // Average with existing point
        atomicAdd(&voxel_counts[voxel_idx], 1);
        int count = voxel_counts[voxel_idx];

        // Accumulate point coordinates
        atomicAdd(&points_out[voxel_idx].x, p.x);
        atomicAdd(&points_out[voxel_idx].y, p.y);
        atomicAdd(&points_out[voxel_idx].z, p.z);
        atomicAdd(&points_out[voxel_idx].r, p.r);
        atomicAdd(&points_out[voxel_idx].g, p.g);
        atomicAdd(&points_out[voxel_idx].b, p.b);
    }
}

/**
 * @brief Average voxel points
 */
__global__ void averageVoxelsKernel(
    Point3D_GPU* points,
    const int* voxel_counts,
    int num_voxels
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_voxels) return;

    int count = voxel_counts[i];
    if (count > 1) {
        float inv_count = 1.0f / count;
        points[i].x *= inv_count;
        points[i].y *= inv_count;
        points[i].z *= inv_count;
        points[i].r *= inv_count;
        points[i].g *= inv_count;
        points[i].b *= inv_count;
    }
}

/**
 * @brief Compute point cloud normals using neighbors
 */
__global__ void computeNormalsKernel(
    const Point3D_GPU* points,
    Point3D_GPU* points_out,
    int num_points,
    int k_neighbors,
    float radius
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_points) return;

    Point3D_GPU query = points[i];
    points_out[i] = query;

    // Simple PCA-based normal estimation
    float mean_x = 0, mean_y = 0, mean_z = 0;
    int neighbor_count = 0;

    // Find neighbors within radius
    for (int j = 0; j < num_points && neighbor_count < k_neighbors; j++) {
        if (i == j) continue;

        Point3D_GPU neighbor = points[j];
        float dx = neighbor.x - query.x;
        float dy = neighbor.y - query.y;
        float dz = neighbor.z - query.z;
        float dist = sqrtf(dx*dx + dy*dy + dz*dz);

        if (dist < radius) {
            mean_x += neighbor.x;
            mean_y += neighbor.y;
            mean_z += neighbor.z;
            neighbor_count++;
        }
    }

    if (neighbor_count < 3) {
        // Not enough neighbors - set normal to zero
        points_out[i].nx = 0;
        points_out[i].ny = 0;
        points_out[i].nz = 1;
        return;
    }

    mean_x /= neighbor_count;
    mean_y /= neighbor_count;
    mean_z /= neighbor_count;

    // Compute covariance matrix
    float cov_xx = 0, cov_yy = 0, cov_zz = 0;
    float cov_xy = 0, cov_xz = 0, cov_yz = 0;

    for (int j = 0; j < num_points; j++) {
        Point3D_GPU neighbor = points[j];
        float dx = neighbor.x - query.x;
        float dy = neighbor.y - query.y;
        float dz = neighbor.z - query.z;
        float dist = sqrtf(dx*dx + dy*dy + dz*dz);

        if (dist < radius && neighbor_count > 0) {
            float cx = neighbor.x - mean_x;
            float cy = neighbor.y - mean_y;
            float cz = neighbor.z - mean_z;

            cov_xx += cx * cx;
            cov_yy += cy * cy;
            cov_zz += cz * cz;
            cov_xy += cx * cy;
            cov_xz += cx * cz;
            cov_yz += cy * cz;
        }
    }

    // Simplified normal estimation (smallest eigenvector approximation)
    // In a real implementation, use proper eigenvalue decomposition
    float nx = cov_yz * cov_yz - cov_yy * cov_zz;
    float ny = cov_xz * cov_xz - cov_xx * cov_zz;
    float nz = cov_xy * cov_xy - cov_xx * cov_yy;

    float norm = sqrtf(nx*nx + ny*ny + nz*nz);
    if (norm > 1e-6f) {
        points_out[i].nx = nx / norm;
        points_out[i].ny = ny / norm;
        points_out[i].nz = nz / norm;
    } else {
        points_out[i].nx = 0;
        points_out[i].ny = 0;
        points_out[i].nz = 1;
    }
}

/**
 * @brief Statistical outlier removal
 */
__global__ void removeOutliersKernel(
    const Point3D_GPU* points_in,
    Point3D_GPU* points_out,
    int* valid_flags,
    int num_points,
    int k_neighbors,
    float std_dev_multiplier
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_points) return;

    Point3D_GPU query = points_in[i];

    // Find k-nearest neighbors
    float distances[50];  // Max k_neighbors
    int neighbor_indices[50];
    int found = 0;

    for (int j = 0; j < num_points && found < k_neighbors; j++) {
        if (i == j) continue;

        Point3D_GPU neighbor = points_in[j];
        float dx = neighbor.x - query.x;
        float dy = neighbor.y - query.y;
        float dz = neighbor.z - query.z;
        float dist = sqrtf(dx*dx + dy*dy + dz*dz);

        // Insert into sorted list
        int insert_pos = found;
        for (int k = 0; k < found; k++) {
            if (dist < distances[k]) {
                insert_pos = k;
                break;
            }
        }

        if (insert_pos < k_neighbors) {
            // Shift elements
            for (int k = min(found, k_neighbors - 1); k > insert_pos; k--) {
                if (k < k_neighbors) {
                    distances[k] = distances[k-1];
                    neighbor_indices[k] = neighbor_indices[k-1];
                }
            }
            distances[insert_pos] = dist;
            neighbor_indices[insert_pos] = j;
            found = min(found + 1, k_neighbors);
        }
    }

    if (found < 3) {
        valid_flags[i] = 0;
        return;
    }

    // Compute mean distance
    float mean_dist = 0;
    for (int k = 0; k < found; k++) {
        mean_dist += distances[k];
    }
    mean_dist /= found;

    // Compute standard deviation
    float variance = 0;
    for (int k = 0; k < found; k++) {
        float diff = distances[k] - mean_dist;
        variance += diff * diff;
    }
    float std_dev = sqrtf(variance / found);

    // Check if point is outlier
    float threshold = mean_dist + std_dev_multiplier * std_dev;
    bool is_inlier = true;
    for (int k = 0; k < found; k++) {
        if (distances[k] > threshold) {
            is_inlier = false;
            break;
        }
    }

    valid_flags[i] = is_inlier ? 1 : 0;
    if (is_inlier) {
        points_out[i] = query;
    }
}

/**
 * @brief Crop point cloud to bounding box
 */
__global__ void cropToBoxKernel(
    const Point3D_GPU* points_in,
    Point3D_GPU* points_out,
    int* valid_flags,
    int num_points,
    float min_x, float min_y, float min_z,
    float max_x, float max_y, float max_z
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i >= num_points) return;

    Point3D_GPU p = points_in[i];

    bool inside = (p.x >= min_x && p.x <= max_x &&
                   p.y >= min_y && p.y <= max_y &&
                   p.z >= min_z && p.z <= max_z);

    valid_flags[i] = inside ? 1 : 0;
    if (inside) {
        points_out[i] = p;
    }
}

// Export kernel launchers
extern "C" {

void launchRGBDToPointCloud(
    const unsigned char* d_rgb,
    const uint16_t* d_depth,
    Point3D_GPU* d_points,
    int* d_valid_count,
    int width, int height,
    float fx, float fy, float cx, float cy,
    float depth_scale,
    float min_depth, float max_depth,
    cudaStream_t stream
) {
    dim3 threads(16, 16);
    dim3 blocks(
        (width + threads.x - 1) / threads.x,
        (height + threads.y - 1) / threads.y
    );

    rgbdToPointCloudKernel<<<blocks, threads, 0, stream>>>(
        d_rgb, d_depth, d_points, d_valid_count,
        width, height, fx, fy, cx, cy,
        depth_scale, min_depth, max_depth
    );
}

void launchVoxelDownsample(
    const Point3D_GPU* d_points_in,
    Point3D_GPU* d_points_out,
    int* d_voxel_indices,
    int* d_voxel_counts,
    int num_points,
    float voxel_size,
    float min_x, float min_y, float min_z,
    int grid_size_x, int grid_size_y, int grid_size_z,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;

    voxelDownsampleKernel<<<blocks, threads, 0, stream>>>(
        d_points_in, d_points_out, d_voxel_indices, d_voxel_counts,
        num_points, voxel_size, min_x, min_y, min_z,
        grid_size_x, grid_size_y, grid_size_z
    );
}

void launchComputeNormals(
    const Point3D_GPU* d_points,
    Point3D_GPU* d_points_out,
    int num_points,
    int k_neighbors,
    float radius,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;

    computeNormalsKernel<<<blocks, threads, 0, stream>>>(
        d_points, d_points_out, num_points, k_neighbors, radius
    );
}

void launchCropToBox(
    const Point3D_GPU* d_points_in,
    Point3D_GPU* d_points_out,
    int* d_valid_flags,
    int num_points,
    const float* min_bounds,
    const float* max_bounds,
    cudaStream_t stream
) {
    int threads = 256;
    int blocks = (num_points + threads - 1) / threads;

    cropToBoxKernel<<<blocks, threads, 0, stream>>>(
        d_points_in, d_points_out, d_valid_flags, num_points,
        min_bounds[0], min_bounds[1], min_bounds[2],
        max_bounds[0], max_bounds[1], max_bounds[2]
    );
}

} // extern "C"

} // namespace cuda
} // namespace visionforge
