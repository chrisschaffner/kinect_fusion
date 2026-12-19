#include "kf/tsdf_volume.hpp"

#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kf {

TsdfVolume::TsdfVolume(const TsdfConfig& config, const Eigen::Vector3f& origin)
    : config_(config), origin_(origin) {
  if (config.resolution <= 0 || config.size_m <= 0.0f || config.truncation_m <= 0.0f ||
      config.max_weight <= 0.0f) {
    throw std::invalid_argument("Invalid TsdfConfig");
  }
  voxel_size_ = config.size_m / static_cast<float>(config.resolution);
  const std::size_t n = static_cast<std::size_t>(config.resolution) *
                        static_cast<std::size_t>(config.resolution) *
                        static_cast<std::size_t>(config.resolution);
  tsdf_.assign(n, 1.0f);
  weight_.assign(n, 0.0f);
}

Eigen::Vector3f TsdfVolume::voxelCenter(int x, int y, int z) const {
  return origin_ + voxel_size_ * Eigen::Vector3f(static_cast<float>(x) + 0.5f,
                                                 static_cast<float>(y) + 0.5f,
                                                 static_cast<float>(z) + 0.5f);
}

void TsdfVolume::integrate(const DepthMap& raw_depth_meters,
                           const CameraIntrinsics& intrinsics,
                           const Eigen::Matrix4f& T_wc) {
  const Eigen::Matrix4f T_cw = T_wc.inverse();
  const Eigen::Matrix3f R_cw = T_cw.topLeftCorner<3, 3>();
  const Eigen::Vector3f t_cw = T_cw.topRightCorner<3, 1>();
  const float mu = config_.truncation_m;
  const int res = config_.resolution;

  for (int z = 0; z < res; ++z) {
    for (int y = 0; y < res; ++y) {
      for (int x = 0; x < res; ++x) {
        const Eigen::Vector3f p_c = R_cw * voxelCenter(x, y, z) + t_cw;
        if (p_c.z() <= 0.0f) {
          continue;
        }

        // Nearest-pixel lookup; pixel centers sit at integer (u, v) as in the vertex maps.
        const int u = static_cast<int>(std::lround(intrinsics.fx * p_c.x() / p_c.z() + intrinsics.cx));
        const int v = static_cast<int>(std::lround(intrinsics.fy * p_c.y() / p_c.z() + intrinsics.cy));
        if (!raw_depth_meters.inBounds(u, v)) {
          continue;
        }
        const float depth = raw_depth_meters.at(u, v);
        if (!isValidDepth(depth)) {
          continue;
        }

        const float sdf = depth - p_c.z();
        if (sdf < -mu) {
          continue;  // Occluded: far behind the observed surface.
        }
        const float f = std::min(1.0f, sdf / mu);
        const float w = 1.0f;

        const std::size_t i = index(x, y, z);
        const float w_old = weight_[i];
        tsdf_[i] = (w_old * tsdf_[i] + w * f) / (w_old + w);
        weight_[i] = std::min(w_old + w, config_.max_weight);
      }
    }
  }
}

}  // namespace kf
