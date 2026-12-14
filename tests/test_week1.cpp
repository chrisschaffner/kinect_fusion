#include "kf/surface_measurement.hpp"
#include "kf/tum_rgbd_loader.hpp"
#include "kf/visualization.hpp"

#include <Eigen/Geometry>

#include <cmath>
#include <filesystem>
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

void testFreeImageUint16Roundtrip() {
  kf::RawDepthImage raw(8, 6, 0);
  raw.at(0, 0) = 5000;   // Top-left = 1.0 m
  raw.at(7, 0) = 10000;  // Top-right = 2.0 m
  raw.at(0, 5) = 15000;  // Bottom-left = 3.0 m
  raw.at(7, 5) = 20000;  // Bottom-right = 4.0 m
  raw.at(3, 2) = 0;      // Invalid pixel

  const std::filesystem::path tmp_path =
      std::filesystem::temp_directory_path() / "kf_test_roundtrip_uint16.png";
  kf::Visualization::saveRawDepthPng(raw, tmp_path.string());

  const kf::RawDepthImage loaded = kf::TumRgbdLoader::loadRawDepthPng(tmp_path.string());
  std::filesystem::remove(tmp_path);

  KF_ASSERT(loaded.width == 8 && loaded.height == 6);
  KF_ASSERT(loaded.at(0, 0) == 5000);
  KF_ASSERT(loaded.at(7, 0) == 10000);
  KF_ASSERT(loaded.at(0, 5) == 15000);
  KF_ASSERT(loaded.at(7, 5) == 20000);
  KF_ASSERT(loaded.at(3, 2) == 0);

  const kf::DepthMap meters = kf::TumRgbdLoader::convertRawDepthToMeters(loaded, 5000.0f);
  KF_ASSERT(std::abs(meters.at(0, 0) - 1.0f) < 1e-6f);
  KF_ASSERT(std::abs(meters.at(7, 0) - 2.0f) < 1e-6f);
  KF_ASSERT(std::abs(meters.at(0, 5) - 3.0f) < 1e-6f);
  KF_ASSERT(std::abs(meters.at(7, 5) - 4.0f) < 1e-6f);
  KF_ASSERT(meters.at(3, 2) == 0.0f);
}

void testBilateralFilterEdgePreservation() {
  const int w = 32;
  const int h = 32;
  kf::DepthMap noisy(w, h, 0.0f);

  for (int v = 0; v < h; ++v) {
    for (int u = 0; u < w; ++u) {
      const float base = (u < w / 2) ? 1.0f : 2.5f;
      const float noise = ((u + v) % 2 == 0) ? 0.01f : -0.01f;
      noisy.at(u, v) = base + noise;
    }
  }
  // Keep one invalid pixel to ensure bilateral does not fill holes.
  noisy.at(5, 5) = 0.0f;

  const kf::DepthMap filtered = kf::SurfaceMeasurement::bilateralFilter(noisy, 3, 4.5f, 0.03f);

  KF_ASSERT(filtered.at(5, 5) == 0.0f);
  // Step edge should be cleanly preserved right on either side of u = 16.
  KF_ASSERT(std::abs(filtered.at(15, 16) - 1.0f) < 0.005f);
  KF_ASSERT(std::abs(filtered.at(16, 16) - 2.5f) < 0.005f);
  // Interior flat region should be smoother than raw noisy amplitude (0.01 m).
  KF_ASSERT(std::abs(filtered.at(8, 16) - 1.0f) < 0.004f);
  KF_ASSERT(std::abs(filtered.at(24, 16) - 2.5f) < 0.004f);
}

void testEdgeAwarePyramidDownsampling() {
  kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  kf::DepthMap depth(K.width, K.height, 1.0f);

  // Place a step jump at column u = 201 (inside 2x2 block u in {200, 201} -> downsampled u=100).
  for (int v = 0; v < K.height; ++v) {
    for (int u = 201; u < K.width; ++u) {
      depth.at(u, v) = 2.0f;
    }
  }

  kf::SurfaceMeasurementConfig cfg;
  cfg.apply_bilateral = false;
  cfg.sigma_range = 0.03f;

  const kf::SurfaceMeasurementPyramid pyr =
      kf::SurfaceMeasurement::buildPyramid(depth, K, cfg);

  KF_ASSERT(pyr.levels.size() == 3);
  KF_ASSERT(pyr.levels[0].depth.width == 640 && pyr.levels[0].depth.height == 480);
  KF_ASSERT(pyr.levels[1].depth.width == 320 && pyr.levels[1].depth.height == 240);
  KF_ASSERT(pyr.levels[2].depth.width == 160 && pyr.levels[2].depth.height == 120);

  KF_ASSERT(std::abs(pyr.levels[1].intrinsics.fx - K.fx * 0.5f) < 1e-5f);
  KF_ASSERT(std::abs(pyr.levels[2].intrinsics.fx - K.fx * 0.25f) < 1e-5f);

  // At level 1, pixel u=100 comes from columns {200 (1.0m), 201 (2.0m)};
  // edge-aware block averaging must keep 1.0m rather than smearing to 1.5m.
  KF_ASSERT(std::abs(pyr.levels[1].depth.at(100, 100) - 1.0f) < 1e-5f);
  KF_ASSERT(std::abs(pyr.levels[1].depth.at(101, 100) - 2.0f) < 1e-5f);
}

void testSyntheticTiltedPlaneVerticesAndNormals() {
  const kf::CameraIntrinsics K = kf::CameraIntrinsics::freiburg1();
  // Plane n_gt^T p + d = 0 facing the camera.
  const Eigen::Vector3f n_gt = Eigen::Vector3f(0.25f, -0.15f, -1.0f).normalized();
  const float d_plane = 1.6f;  // At (0,0,z): n_z * z + d = 0 -> z = 1.6 / |n_z| > 0.

  kf::DepthMap depth(K.width, K.height, 0.0f);
  for (int v = 0; v < K.height; ++v) {
    for (int u = 0; u < K.width; ++u) {
      const Eigen::Vector3f ray(
          (static_cast<float>(u) - K.cx) / K.fx,
          (static_cast<float>(v) - K.cy) / K.fy,
          1.0f);
      const float denom = n_gt.dot(ray);
      if (denom < -1e-3f) {
        depth.at(u, v) = -d_plane / denom;
      }
    }
  }

  kf::SurfaceMeasurementConfig cfg;
  cfg.apply_bilateral = false;  // Check exact geometric back-projection & normal recovery.
  const kf::SurfaceMeasurementPyramid pyr = kf::SurfaceMeasurement::buildPyramid(depth, K, cfg);

  for (const auto& lvl : pyr.levels) {
    const int cu = lvl.depth.width / 2;
    const int cv = lvl.depth.height / 2;
    const Eigen::Vector3f& v_center = lvl.vertices.at(cu, cv);
    const Eigen::Vector3f& n_center = lvl.normals.at(cu, cv);

    KF_ASSERT(kf::isValidVertex(v_center));
    KF_ASSERT(kf::isValidNormal(n_center));
    KF_ASSERT(std::abs(n_gt.dot(v_center) + d_plane) < 1e-4f);
    KF_ASSERT(std::abs(n_center.norm() - 1.0f) < 1e-5f);
    KF_ASSERT(n_center.dot(n_gt) > 0.9999f);
  }
}

void testFr1XyzIfPresent() {
  const std::filesystem::path fr1_dir =
      std::filesystem::path(KF_SOURCE_DIR) / "data" / "rgbd_dataset_freiburg1_xyz";
  if (!std::filesystem::exists(fr1_dir / "depth.txt")) {
    std::cout << "[SKIP] fr1/xyz not found at " << fr1_dir << "\n";
    return;
  }

  kf::TumRgbdLoader loader(fr1_dir.string(), kf::CameraIntrinsics::freiburg1());
  loader.loadIndex();
  KF_ASSERT(loader.numFrames() > 100);
  KF_ASSERT(loader.frames()[0].has_rgb);
  KF_ASSERT(loader.frames()[0].has_groundtruth);

  const kf::RawDepthImage raw = loader.loadRawDepth(0);
  KF_ASSERT(raw.width == 640 && raw.height == 480);

  const kf::DepthScaleStats scale_stats =
      kf::TumRgbdLoader::computeDepthStats(raw, loader.intrinsics().depth_scale);
  KF_ASSERT(scale_stats.valid_pixels > raw.size() / 2);
  KF_ASSERT(scale_stats.meters_median > 0.5 && scale_stats.meters_median < 3.0);

  const kf::DepthMap depth_m =
      kf::TumRgbdLoader::convertRawDepthToMeters(raw, loader.intrinsics().depth_scale);
  const kf::SurfaceMeasurementPyramid pyr =
      kf::SurfaceMeasurement::buildPyramid(depth_m, loader.intrinsics());

  KF_ASSERT(pyr.levels.size() == 3);
  for (const auto& lvl : pyr.levels) {
    const kf::PyramidLevelStats stats = kf::SurfaceMeasurement::computeLevelStats(lvl);
    KF_ASSERT(stats.valid_vertices > stats.total_pixels / 2);
    KF_ASSERT(stats.valid_normals > stats.total_pixels / 2);
    KF_ASSERT(stats.min_normal_norm > 0.999f && stats.max_normal_norm < 1.001f);
    KF_ASSERT(stats.camera_facing_normals == stats.valid_normals);
  }
  std::cout << "[PASS] fr1/xyz loader, depth scale (" << scale_stats.meters_median
            << " m median), and 3-level pyramid\n";
}

}  // namespace

int main() {
  try {
    testFreeImageUint16Roundtrip();
    std::cout << "[PASS] FreeImage 16-bit uint16 PNG roundtrip\n";

    testBilateralFilterEdgePreservation();
    std::cout << "[PASS] Bilateral filter denoising & edge preservation\n";

    testEdgeAwarePyramidDownsampling();
    std::cout << "[PASS] Edge-aware 3-level pyramid downsampling\n";

    testSyntheticTiltedPlaneVerticesAndNormals();
    std::cout << "[PASS] Synthetic plane vertex & normal pyramid recovery\n";

    testFr1XyzIfPresent();
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
  }
}
