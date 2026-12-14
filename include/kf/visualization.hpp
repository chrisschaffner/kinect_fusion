#pragma once

#include "kf/types.hpp"

#include <string>

namespace kf {

/// FreeImage-based serialization and visualization helpers for Week 1 inspection.
class Visualization {
 public:
  /// Saves an RGB8 image to disk (PNG/BMP/etc., inferred from path).
  static void saveRgbPng(const RgbImage& image, const std::string& file_path);

  /// Saves a 16-bit uint16 raw depth image as a lossless PNG (useful for tests/debugging).
  static void saveRawDepthPng(const RawDepthImage& raw_depth, const std::string& file_path);

  /// Colorizes a metric depth map in [min_depth_m, max_depth_m] (invalid pixels rendered black).
  static RgbImage colorizeDepth(const DepthMap& depth_meters,
                                float min_depth_m = 0.4f,
                                float max_depth_m = 4.0f);

  /// Visualizes a normal map using RGB = (0.5 * n + 0.5) * 255 (invalid normals rendered black).
  static RgbImage colorizeNormals(const NormalMap& normals);

  /// Visualizes a camera-space vertex map by mapping X, Y, Z coordinates to RGB.
  static RgbImage colorizeVertices(const VertexMap& vertices,
                                   float max_xy_m = 2.0f,
                                   float max_z_m = 4.0f);
};

}  // namespace kf
