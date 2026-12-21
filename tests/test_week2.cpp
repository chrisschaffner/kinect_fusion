#include "kf/marching_cubes.hpp"
#include "kf/pose_estimation.hpp"
#include "kf/surface_measurement.hpp"
#include "kf/tsdf_volume.hpp"
#include "kf/tum_rgbd_loader.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

#define KF_ASSERT(cond)                                                                      \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      throw std::runtime_error(std::string("Assertion failed: ") + #cond + " at " +          \
                               __FILE__ + ":" + std::to_string(__LINE__));                   \
    }                                                                                        \
  } while (false)

/// Renders the depth map of world planes (n, d) with n^T p + d = 0 seen from camera pose T_wc.
kf::DepthMap renderPlanes(const kf::CameraIntrinsics& K,
                          const Eigen::Matrix4f& T_wc,
                          const std::vector<Eigen::Vector4f>& planes) {
  const Eigen::Matrix3f R = T_wc.topLeftCorner<3, 3>();
  const Eigen::Vector3f o = T_wc.topRightCorner<3, 1>();
  kf::DepthMap depth(K.width, K.height, 0.0f);
  for (int v = 0; v < K.height; ++v) {
    for (int u = 0; u < K.width; ++u) {
      // With ray_c.z() == 1 the ray parameter s equals the camera-space depth.
      const Eigen::Vector3f ray_c((static_cast<float>(u) - K.cx) / K.fx,
                                  (static_cast<float>(v) - K.cy) / K.fy, 1.0f);
      const Eigen::Vector3f ray_w = R * ray_c;
      float best = 0.0f;
      for (const Eigen::Vector4f& plane : planes) {
        const float denom = plane.head<3>().dot(ray_w);
        if (std::abs(denom) < 1e-3f) {
          continue;
        }
        const float s = -(plane.head<3>().dot(o) + plane.w()) / denom;
        if (s > 0.0f && (best == 0.0f || s < best)) {
          best = s;
        }
      }
      depth.at(u, v) = best;
    }
  }
  return depth;
}

Eigen::Matrix4f makePose(float angle_rad, const Eigen::Vector3f& axis, const Eigen::Vector3f& t) {
  Eigen::Matrix4f T = Eigen::Matrix4f::Identity();
  T.topLeftCorner<3, 3>() = Eigen::AngleAxisf(angle_rad, axis.normalized()).toRotationMatrix();
  T.topRightCorner<3, 1>() = t;
  return T;
}

float rotationErrorDeg(const Eigen::Matrix4f& A, const Eigen::Matrix4f& B) {
  const Eigen::Matrix3f R = A.topLeftCorner<3, 3>().transpose() * B.topLeftCorner<3, 3>();
  return Eigen::AngleAxisf(R).angle() * 180.0f / 3.14159265f;
}

float translationError(const Eigen::Matrix4f& A, const Eigen::Matrix4f& B) {
  return (A.topRightCorner<3, 1>() - B.topRightCorner<3, 1>()).norm();
}

kf::SurfaceMeasurementPyramid unfilteredPyramid(const kf::DepthMap& depth,
                                                const kf::CameraIntrinsics& K) {
  kf::SurfaceMeasurementConfig cfg;
  cfg.apply_bilateral = false;
  return kf::SurfaceMeasurement::buildPyramid(depth, K, cfg);
}

void testTsdfPlaneZeroCrossing() {
  const kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  const Eigen::Vector3f n_c = Eigen::Vector3f(0.25f, -0.15f, -1.0f).normalized();
  const float d_c = 1.6f;
  const kf::DepthMap depth = renderPlanes(K, Eigen::Matrix4f::Identity(), {{n_c.x(), n_c.y(), n_c.z(), d_c}});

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

  const kf::TriangleMesh mesh = kf::MarchingCubes::extract(volume);
  KF_ASSERT(!mesh.faces.empty());
  for (const Eigen::Vector3f& p_w : mesh.vertices) {
    const Eigen::Vector3f p_c = (T_cw * p_w.homogeneous()).head<3>();
    KF_ASSERT(std::abs(n_c.dot(p_c) + d_c) < 0.5f * volume.voxelSize());
  }
  std::cout << "  Marching Cubes: " << mesh.vertices.size() << " vertices, " << mesh.faces.size()
            << " faces, all on the plane\n";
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

void testIcpRecoversKnownTransform() {
  const kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  // Room corner (back wall, floor, side wall) constrains all 6 degrees of freedom.
  const std::vector<Eigen::Vector4f> corner = {
      {0.0f, 0.0f, 1.0f, -2.5f}, {0.0f, 1.0f, 0.0f, -0.6f}, {1.0f, 0.0f, 0.0f, 0.8f}};
  // Fast but realistic motion between two 30 Hz frames.
  const Eigen::Matrix4f T_gt =
      makePose(1.0f * 3.14159265f / 180.0f, {1.0f, 2.0f, 0.5f}, {0.01f, -0.005f, 0.015f});

  const kf::SurfaceMeasurementPyramid model_frame =
      unfilteredPyramid(renderPlanes(K, Eigen::Matrix4f::Identity(), corner), K);
  const kf::SurfaceMeasurementPyramid frame = unfilteredPyramid(renderPlanes(K, T_gt, corner), K);
  const std::vector<kf::ModelLevel> model =
      kf::PoseEstimation::toWorldModel(model_frame, Eigen::Matrix4f::Identity());

  const kf::IcpResult res = kf::PoseEstimation::estimatePose(
      frame, model, Eigen::Matrix4f::Identity(), Eigen::Matrix4f::Identity());

  KF_ASSERT(res.valid);
  KF_ASSERT(translationError(res.T_wc, T_gt) < 1e-3f);
  KF_ASSERT(rotationErrorDeg(res.T_wc, T_gt) < 0.1f);
  KF_ASSERT(res.stats.size() == 19);
  KF_ASSERT(res.stats.back().rmse_m < 0.1f * res.stats.front().rmse_m);
  std::cout << "  error " << translationError(res.T_wc, T_gt) * 1000.0f << " mm / "
            << rotationErrorDeg(res.T_wc, T_gt) << " deg, rmse " << res.stats.front().rmse_m * 1000.0f
            << " -> " << res.stats.back().rmse_m * 1000.0f << " mm\n";
}

void testIcpRejectsDegeneratePlane() {
  const kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  // A single wall leaves sliding along it unconstrained.
  const std::vector<Eigen::Vector4f> wall = {{0.0f, 0.0f, 1.0f, -2.0f}};
  const Eigen::Matrix4f T_gt = makePose(0.02f, {0.0f, 0.0f, 1.0f}, {0.02f, 0.0f, 0.01f});

  const kf::SurfaceMeasurementPyramid model_frame =
      unfilteredPyramid(renderPlanes(K, Eigen::Matrix4f::Identity(), wall), K);
  const kf::SurfaceMeasurementPyramid frame = unfilteredPyramid(renderPlanes(K, T_gt, wall), K);
  const kf::IcpResult res = kf::PoseEstimation::estimatePose(
      frame, kf::PoseEstimation::toWorldModel(model_frame, Eigen::Matrix4f::Identity()),
      Eigen::Matrix4f::Identity(), Eigen::Matrix4f::Identity());

  KF_ASSERT(!res.valid);
  KF_ASSERT(res.T_wc.isIdentity());
  std::cout << "  eigenvalue ratio " << res.stats.back().eigenvalue_ratio << "\n";
}

void testIcpFr1XyzIfPresent() {
  const std::filesystem::path fr1_dir =
      std::filesystem::path(KF_SOURCE_DIR) / "data" / "rgbd_dataset_freiburg1_xyz";
  if (!std::filesystem::exists(fr1_dir / "depth.txt")) {
    std::cout << "[SKIP] fr1/xyz not found at " << fr1_dir << "\n";
    return;
  }

  kf::TumRgbdLoader loader(fr1_dir.string(), kf::CameraIntrinsics::freiburg1());
  loader.loadIndex();
  const std::size_t a = 0;
  const std::size_t b = 10;
  const kf::SurfaceMeasurementPyramid pyr_a =
      kf::SurfaceMeasurement::buildPyramid(loader.loadDepthMeters(a), loader.intrinsics());
  const kf::SurfaceMeasurementPyramid pyr_b =
      kf::SurfaceMeasurement::buildPyramid(loader.loadDepthMeters(b), loader.intrinsics());

  // Relative motion a -> b, with frame a as the world origin.
  const Eigen::Matrix4f T_gt = loader.frames()[a].T_wc.inverse() * loader.frames()[b].T_wc;
  const kf::IcpResult res = kf::PoseEstimation::estimatePose(
      pyr_b, kf::PoseEstimation::toWorldModel(pyr_a, Eigen::Matrix4f::Identity()),
      Eigen::Matrix4f::Identity(), Eigen::Matrix4f::Identity());

  KF_ASSERT(res.valid);
  KF_ASSERT(translationError(res.T_wc, T_gt) < 0.05f);
  KF_ASSERT(rotationErrorDeg(res.T_wc, T_gt) < 3.0f);
  std::cout << "[PASS] fr1/xyz ICP frames " << a << " -> " << b << ": GT motion "
            << T_gt.topRightCorner<3, 1>().norm() * 1000.0f << " mm, error "
            << translationError(res.T_wc, T_gt) * 1000.0f << " mm / "
            << rotationErrorDeg(res.T_wc, T_gt) << " deg\n";
}

}  // namespace

int main() {
  try {
    testTsdfPlaneZeroCrossing();
    std::cout << "[PASS] TSDF zero crossing and Marching Cubes on a synthetic tilted plane\n";

    testTsdfWeightsTruncationAndOcclusion();
    std::cout << "[PASS] TSDF truncation, occlusion and weight cap\n";

    testIcpRecoversKnownTransform();
    std::cout << "[PASS] ICP recovers a known rigid transform\n";

    testIcpRejectsDegeneratePlane();
    std::cout << "[PASS] ICP rejects a degenerate single-plane scene\n";

    testIcpFr1XyzIfPresent();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
