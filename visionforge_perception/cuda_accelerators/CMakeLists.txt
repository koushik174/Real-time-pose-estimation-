cmake_minimum_required(VERSION 3.16)

# CUDA architecture (adjust based on your GPU)
# RTX 30xx: 86, RTX 40xx: 89, A100: 80, V100: 70
set(CMAKE_CUDA_ARCHITECTURES 75 86 89)

# CUDA sources
set(CUDA_SOURCES
    kernels/nms_kernel.cu
    kernels/pointcloud_kernel.cu
    kernels/depth_processing_kernel.cu
    kernels/feature_extraction_kernel.cu
    src/cuda_nms.cpp
    src/cuda_pointcloud.cpp
    src/cuda_depth_processor.cpp
    src/cuda_feature_extractor.cpp
)

# Create CUDA accelerators library
add_library(cuda_accelerators SHARED ${CUDA_SOURCES})

target_include_directories(cuda_accelerators
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        ${CUDA_INCLUDE_DIRS}
)

target_link_libraries(cuda_accelerators
    PUBLIC
        CUDA::cudart
        CUDA::cublas
        ${OpenCV_LIBS}
)

# Set CUDA compilation flags
set_target_properties(cuda_accelerators PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
    CUDA_RESOLVE_DEVICE_SYMBOLS ON
    POSITION_INDEPENDENT_CODE ON
)

# Install
install(TARGETS cuda_accelerators
    EXPORT cuda_accelerators
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin
)

install(DIRECTORY include/
    DESTINATION include
)
