#include "kf/tsdf_volume.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace {

#define KF_ASSERT(cond)                                                                      \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      throw std::runtime_error(std::string("Assertion failed: ") + #cond + " at " +          \
                               __FILE__ + ":" + std::to_string(__LINE__));                   \
    }                                                                                        \
  } while (false)

/// Renders the depth map of the plane n^T p + d = 0 (camera frame) seen by camera K.
kf::DepthMap renderPlane(const kf::CameraIntrinsics& K, const Eigen::Vector3f& n, float d) {
  kf::DepthMap depth(K.width, K.height, 0.0f);
  for (int v = 0; v < K.height; ++v) {
    for (int u = 0; u < K.width; ++u) {
      const Eigen::Vector3f ray((static_cast<float>(u) - K.cx) / K.fx,
                                (static_cast<float>(v) - K.cy) / K.fy, 1.0f);
      const float denom = n.dot(ray);
      if (denom < -1e-3f) {
        depth.at(u, v) = -d / denom;
      }
    }
  }
  return depth;
}

void testTsdfPlaneZeroCrossing() {
  const kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  const Eigen::Vector3f n_c = Eigen::Vector3f(0.25f, -0.15f, -1.0f).normalized();
  const float d_c = 1.6f;
  const kf::DepthMap depth = renderPlane(K, n_c, d_c);

  // Non-identity camera pose, so the world <-> camera convention is exercised too.
  Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
  T_wc.topLeftCorner<3, 3>() =
      Eigen::AngleAxisf(0.17f, Eigen::Vector3f(0.2f, 1.0f, 0.1f).normalized()).toRotationMatrix();
  T_wc.topRightCorner<3, 1>() = Eigen::Vector3f(0.3f, -0.2f, 0.5f);
  const Eigen::Matrix4f T_cw = T_wc.inverse();

  kf::TsdfConfig cfg;
  cfg.resolution = 64;
  cfg.size_m = 1.0f;
  cfg.truncation_m = 0.05f;
  const Eigen::Vector3f center_c(0.0f, 0.0f, -d_c / n_c.z());
  const Eigen::Vector3f center_w = (T_wc * center_c.homogeneous()).head<3>();
  kf::TsdfVolume volume(cfg, center_w - Eigen::Vector3f::Constant(0.5f * cfg.size_m));
  volume.integrate(depth, K, T_wc);

  // Walk every voxel column along z, interpolate each +/- sign change, and check that the
  // zero crossing lies on the plane.
  const int res = volume.resolution();
  int crossings = 0;
  float max_err = 0.0f;
  for (int y = 0; y < res; ++y) {
    for (int x = 0; x < res; ++x) {
      for (int z = 0; z + 1 < res; ++z) {
        if (volume.weight(x, y, z) <= 0.0f || volume.weight(x, y, z + 1) <= 0.0f) {
          continue;
        }
        const float f0 = volume.tsdf(x, y, z);
        const float f1 = volume.tsdf(x, y, z + 1);
        if ((f0 > 0.0f) == (f1 > 0.0f)) {
          continue;
        }
        const float t = f0 / (f0 - f1);
        const Eigen::Vector3f p_w =
            volume.voxelCenter(x, y, z) + t * (volume.voxelCenter(x, y, z + 1) - volume.voxelCenter(x, y, z));
        const Eigen::Vector3f p_c = (T_cw * p_w.homogeneous()).head<3>();
        max_err = std::max(max_err, std::abs(n_c.dot(p_c) + d_c));
        ++crossings;
      }
    }
  }

  KF_ASSERT(crossings > res * res / 4);
  KF_ASSERT(max_err < 0.5f * volume.voxelSize());
  std::cout << "  " << crossings << " zero crossings, max plane distance " << max_err * 1000.0f
            << " mm (voxel " << volume.voxelSize() * 1000.0f << " mm)\n";
}

void testTsdfWeightsTruncationAndOcclusion() {
  const kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  const kf::DepthMap depth(K.width, K.height, 1.5f);  // Fronto-parallel wall at 1.5 m.

  kf::TsdfConfig cfg;
  cfg.resolution = 64;
  cfg.size_m = 1.0f;
  cfg.truncation_m = 0.05f;
  cfg.max_weight = 1.5f;
  kf::TsdfVolume volume(cfg, Eigen::Vector3f(-0.5f, -0.5f, 1.0f));

  const int c = cfg.resolution / 2;
  auto zIndexAt = [&](float z_m) {
    return static_cast<int>((z_m - volume.origin().z()) / volume.voxelSize());
  };
  const int z_free = zIndexAt(1.3f);      // sdf = +0.2 m -> truncated to +1
  const int z_near = zIndexAt(1.51f);     // within +/- mu of the wall
  const int z_occluded = zIndexAt(1.7f);  // sdf = -0.2 m -> never updated

  volume.integrate(depth, K, Eigen::Matrix4f::Identity());
  const float f_near = volume.tsdf(c, c, z_near);
  const float sdf_near = 1.5f - volume.voxelCenter(c, c, z_near).z();
  KF_ASSERT(std::abs(f_near - sdf_near / cfg.truncation_m) < 1e-5f);
  KF_ASSERT(volume.tsdf(c, c, z_free) == 1.0f);
  KF_ASSERT(volume.weight(c, c, z_free) == 1.0f);
  KF_ASSERT(volume.weight(c, c, z_occluded) == 0.0f);

  // Fusing the same frame again keeps F and accumulates W up to W_max.
  volume.integrate(depth, K, Eigen::Matrix4f::Identity());
  KF_ASSERT(std::abs(volume.tsdf(c, c, z_near) - f_near) < 1e-6f);
  KF_ASSERT(volume.weight(c, c, z_near) == cfg.max_weight);
  KF_ASSERT(volume.weight(c, c, z_occluded) == 0.0f);
}

}  // namespace

int main() {
  try {
    testTsdfPlaneZeroCrossing();
    std::cout << "[PASS] TSDF zero crossing on a synthetic tilted plane\n";

    testTsdfWeightsTruncationAndOcclusion();
    std::cout << "[PASS] TSDF truncation, occlusion and weight cap\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
