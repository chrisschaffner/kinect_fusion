#pragma once

#include <Eigen/Core>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace kf {

/// Pinhole camera intrinsics and TUM depth scaling parameters.
struct CameraIntrinsics {
  float fx = 517.3f;
  float fy = 516.5f;
  float cx = 318.6f;
  float cy = 255.3f;
  int width = 640;
  int height = 480;
  float depth_scale = 5000.0f;  ///< Raw uint16 depth units per meter (TUM RGB-D: 5000).

  /// Standard TUM RGB-D Freiburg 1 depth camera intrinsics.
  static CameraIntrinsics freiburg1() {
    return {517.3f, 516.5f, 318.6f, 255.3f, 640, 480, 5000.0f};
  }

  /// Standard TUM RGB-D Freiburg 2 depth camera intrinsics.
  static CameraIntrinsics freiburg2() {
    return {520.9f, 521.0f, 325.1f, 249.7f, 640, 480, 5000.0f};
  }

  /// Standard TUM RGB-D Freiburg 3 depth camera intrinsics.
  static CameraIntrinsics freiburg3() {
    return {535.4f, 539.2f, 320.1f, 247.6f, 640, 480, 5000.0f};
  }

  /// Returns intrinsics for the next coarser 2x downsampled pyramid level.
  /// Accounts for the 0.5 px shift of 2x2 block centers when pixel centers are at integer indices.
  CameraIntrinsics downsample() const {
    return {fx * 0.5f,          fy * 0.5f,          (cx - 0.5f) * 0.5f, (cy - 0.5f) * 0.5f,
            width / 2,          height / 2,         depth_scale};
  }

  /// Returns the 3x3 pinhole intrinsic matrix K.
  Eigen::Matrix3f K() const {
    Eigen::Matrix3f mat = Eigen::Matrix3f::Identity();
    mat(0, 0) = fx;
    mat(1, 1) = fy;
    mat(0, 2) = cx;
    mat(1, 2) = cy;
    return mat;
  }

  /// Returns the inverse intrinsic matrix K^{-1}.
  Eigen::Matrix3f Kinv() const {
    Eigen::Matrix3f mat = Eigen::Matrix3f::Identity();
    mat(0, 0) = 1.0f / fx;
    mat(1, 1) = 1.0f / fy;
    mat(0, 2) = -cx / fx;
    mat(1, 2) = -cy / fy;
    return mat;
  }
};

/// Row-major 2D image container indexed by (u, v) = (column, row).
template <typename T>
struct Image2D {
  int width = 0;
  int height = 0;
  std::vector<T> data;

  Image2D() = default;
  Image2D(int w, int h, const T& fill = T{})
      : width(w), height(h), data(static_cast<std::size_t>(w) * static_cast<std::size_t>(h), fill) {}

  bool empty() const { return width <= 0 || height <= 0 || data.empty(); }
  std::size_t size() const { return data.size(); }

  bool inBounds(int u, int v) const {
    return u >= 0 && u < width && v >= 0 && v < height;
  }

  T& at(int u, int v) {
    return data[static_cast<std::size_t>(v) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(u)];
  }

  const T& at(int u, int v) const {
    return data[static_cast<std::size_t>(v) * static_cast<std::size_t>(width) +
                static_cast<std::size_t>(u)];
  }
};

using RawDepthImage = Image2D<std::uint16_t>;
using DepthMap = Image2D<float>;
using VertexMap = Image2D<Eigen::Vector3f>;
using NormalMap = Image2D<Eigen::Vector3f>;
using RgbImage = Image2D<std::array<std::uint8_t, 3>>;

/// Returns true if a metric depth value (meters) is finite and strictly positive.
inline bool isValidDepth(float d) {
  return std::isfinite(d) && d > 0.0f;
}

/// Returns true if a camera-space vertex is finite and lies in front of the camera.
inline bool isValidVertex(const Eigen::Vector3f& v) {
  return v.allFinite() && v.z() > 0.0f;
}

/// Returns true if a surface normal is finite and unit-length (non-zero).
inline bool isValidNormal(const Eigen::Vector3f& n) {
  return n.allFinite() && n.squaredNorm() > 0.5f;
}

/// Single level of the KinectFusion surface measurement pyramid.
struct PyramidLevel {
  int level = 0;
  CameraIntrinsics intrinsics;
  DepthMap depth;
  VertexMap vertices;
  NormalMap normals;
};

/// Multi-scale surface measurement output for one depth frame R_k.
struct SurfaceMeasurementPyramid {
  static constexpr int kDefaultLevels = 3;

  DepthMap raw_depth_meters;  ///< Unfiltered metric depth R_k in meters.
  std::vector<PyramidLevel> levels;
};

}  // namespace kf
