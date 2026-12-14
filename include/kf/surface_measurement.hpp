#pragma once

#include "kf/types.hpp"

#include <cstddef>

namespace kf {

/// Configuration parameters for KinectFusion Stage 1 (Surface Measurement).
struct SurfaceMeasurementConfig {
  int num_levels = SurfaceMeasurementPyramid::kDefaultLevels;  ///< Number of pyramid levels (default 3).
  int bilateral_radius = 3;      ///< Spatial filter half-window radius in pixels (7x7 for radius=3).
  float sigma_spatial = 4.5f;    ///< Spatial Gaussian sigma in pixels.
  float sigma_range = 0.03f;     ///< Range (depth) Gaussian sigma in meters (30 mm).
  bool apply_bilateral = true;   ///< Enable/disable bilateral filter (useful for later ablations).
};

/// Summary statistics for inspecting a single pyramid level.
struct PyramidLevelStats {
  int level = 0;
  int width = 0;
  int height = 0;
  std::size_t total_pixels = 0;
  std::size_t valid_depths = 0;
  std::size_t valid_vertices = 0;
  std::size_t valid_normals = 0;
  float min_depth_m = 0.0f;
  float max_depth_m = 0.0f;
  double mean_depth_m = 0.0;
  float min_normal_norm = 0.0f;
  float max_normal_norm = 0.0f;
  std::size_t camera_facing_normals = 0;
};

/// KinectFusion Stage 1: Bilateral filtering and 3-level vertex/normal pyramid construction.
class SurfaceMeasurement {
 public:
  /// Runs the full Stage 1 pipeline on a metric depth map R_k -> 3-level pyramid.
  static SurfaceMeasurementPyramid buildPyramid(
      const DepthMap& raw_depth_meters,
      const CameraIntrinsics& base_intrinsics,
      const SurfaceMeasurementConfig& config = {});

  /// Applies an edge-preserving bilateral filter to a metric depth map (invalid pixels stay 0).
  static DepthMap bilateralFilter(const DepthMap& depth_meters,
                                  int radius = 3,
                                  float sigma_spatial = 4.5f,
                                  float sigma_range = 0.03f);

  /// Downsamples a depth map by 2x using edge-aware 2x2 block averaging (within 3*sigma_range).
  static DepthMap downsampleDepthEdgeAware(const DepthMap& src, float sigma_range = 0.03f);

  /// Back-projects a metric depth map into a camera-space 3D vertex map using intrinsics K.
  static VertexMap computeVertexMap(const DepthMap& depth_meters,
                                    const CameraIntrinsics& intrinsics);

  /// Computes unit surface normals via forward finite-difference cross products facing the camera.
  static NormalMap computeNormalMap(const VertexMap& vertices);

  /// Computes inspection statistics for a single pyramid level.
  static PyramidLevelStats computeLevelStats(const PyramidLevel& level);
};

}  // namespace kf
