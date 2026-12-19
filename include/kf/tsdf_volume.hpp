#pragma once

#include "kf/types.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <vector>

namespace kf {

/// Configuration parameters for KinectFusion Stage 3 (Volumetric Integration).
struct TsdfConfig {
  int resolution = 256;        ///< Voxels per axis.
  float size_m = 3.0f;         ///< Edge length of the cubic volume in meters.
  float truncation_m = 0.03f;  ///< Truncation distance mu in meters.
  float max_weight = 128.0f;   ///< Weight cap W_max.
};

/// Dense TSDF grid storing a normalized truncated signed distance F in [-1, 1] and weight W per
/// voxel. F > 0 lies in front of the surface (free space), F < 0 behind it.
class TsdfVolume {
 public:
  /// Creates an empty volume whose corner voxel (0, 0, 0) starts at world position origin.
  TsdfVolume(const TsdfConfig& config, const Eigen::Vector3f& origin);

  /// Fuses a raw metric depth map R_k taken from camera pose T_wc (camera -> world).
  void integrate(const DepthMap& raw_depth_meters,
                 const CameraIntrinsics& intrinsics,
                 const Eigen::Matrix4f& T_wc);

  /// World-space center of voxel (x, y, z).
  Eigen::Vector3f voxelCenter(int x, int y, int z) const;

  float tsdf(int x, int y, int z) const { return tsdf_[index(x, y, z)]; }
  float weight(int x, int y, int z) const { return weight_[index(x, y, z)]; }

  int resolution() const { return config_.resolution; }
  float voxelSize() const { return voxel_size_; }
  const TsdfConfig& config() const { return config_; }
  const Eigen::Vector3f& origin() const { return origin_; }

 private:
  std::size_t index(int x, int y, int z) const {
    const auto r = static_cast<std::size_t>(config_.resolution);
    return (static_cast<std::size_t>(z) * r + static_cast<std::size_t>(y)) * r +
           static_cast<std::size_t>(x);
  }

  TsdfConfig config_;
  Eigen::Vector3f origin_;
  float voxel_size_;
  std::vector<float> tsdf_;
  std::vector<float> weight_;
};

}  // namespace kf
