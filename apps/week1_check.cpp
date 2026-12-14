#include "kf/surface_measurement.hpp"
#include "kf/tum_rgbd_loader.hpp"
#include "kf/visualization.hpp"

#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <string>

namespace {

void printUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "Options:\n"
            << "  --dataset <dir>    Path to TUM RGB-D sequence (default: data/rgbd_dataset_freiburg1_xyz)\n"
            << "  --frame <idx>      Frame index to inspect (default: 0)\n"
            << "  --out <dir>        Output directory for inspection PNGs (default: output/week1)\n"
            << "  --no-bilateral     Disable bilateral filtering\n"
            << "  --help             Show this help\n";
}

/// Finds a valid pixel near (u0, v0) for printing sample vertex/normal values.
bool findSamplePixel(const kf::PyramidLevel& level, int& out_u, int& out_v) {
  const int cu = level.depth.width / 2;
  const int cv = level.depth.height / 2;
  for (int r = 0; r < std::min(level.depth.width, level.depth.height) / 2; ++r) {
    for (int dv = -r; dv <= r; ++dv) {
      for (int du = -r; du <= r; ++du) {
        const int u = cu + du;
        const int v = cv + dv;
        if (!level.depth.inBounds(u, v)) {
          continue;
        }
        if (kf::isValidVertex(level.vertices.at(u, v)) &&
            kf::isValidNormal(level.normals.at(u, v))) {
          out_u = u;
          out_v = v;
          return true;
        }
      }
    }
  }
  return false;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dataset_dir = "data/rgbd_dataset_freiburg1_xyz";
  std::size_t frame_idx = 0;
  std::string out_dir = "output/week1";
  kf::SurfaceMeasurementConfig config;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--dataset" && i + 1 < argc) {
      dataset_dir = argv[++i];
    } else if (arg == "--frame" && i + 1 < argc) {
      frame_idx = static_cast<std::size_t>(std::stoul(argv[++i]));
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
    } else if (arg == "--no-bilateral") {
      config.apply_bilateral = false;
    } else if (arg == "--help" || arg == "-h") {
      printUsage(argv[0]);
      return 0;
    } else {
      std::cerr << "Unknown or incomplete argument: " << arg << "\n";
      printUsage(argv[0]);
      return 1;
    }
  }

  try {
    const kf::CameraIntrinsics intrinsics = kf::TumRgbdLoader::inferIntrinsicsFromPath(dataset_dir);
    kf::TumRgbdLoader loader(dataset_dir, intrinsics);
    loader.loadIndex();

    std::size_t rgb_count = 0;
    std::size_t gt_count = 0;
    for (const auto& f : loader.frames()) {
      rgb_count += f.has_rgb ? 1 : 0;
      gt_count += f.has_groundtruth ? 1 : 0;
    }

    std::cout << "=== TUM RGB-D Dataset Loaded ===\n"
              << "Directory:        " << loader.datasetDir() << "\n"
              << "Depth frames:     " << loader.numFrames() << "\n"
              << "Associated RGB:   " << rgb_count << "\n"
              << "Associated GT:    " << gt_count << "\n"
              << "Intrinsics K:     fx=" << intrinsics.fx << " fy=" << intrinsics.fy
              << " cx=" << intrinsics.cx << " cy=" << intrinsics.cy
              << " (" << intrinsics.width << "x" << intrinsics.height << ")\n"
              << "Depth scale:      " << intrinsics.depth_scale << " raw units / meter\n\n";

    if (frame_idx >= loader.numFrames()) {
      std::cerr << "Requested frame " << frame_idx << " >= numFrames (" << loader.numFrames() << ")\n";
      return 1;
    }

    const auto& frame = loader.frames()[frame_idx];
    const kf::RawDepthImage raw_depth = loader.loadRawDepth(frame_idx);
    const kf::DepthScaleStats scale_stats =
        kf::TumRgbdLoader::computeDepthStats(raw_depth, intrinsics.depth_scale);

    std::cout << "=== Frame " << frame_idx << " Depth Scale Verification ===\n"
              << std::fixed << std::setprecision(4)
              << "Timestamp:        " << frame.depth_timestamp << " s\n"
              << "Resolution:       " << raw_depth.width << "x" << raw_depth.height << "\n"
              << "Valid pixels:     " << scale_stats.valid_pixels << " / " << scale_stats.total_pixels
              << " (" << std::setprecision(1)
              << (100.0 * static_cast<double>(scale_stats.valid_pixels) /
                  static_cast<double>(scale_stats.total_pixels))
              << "%)\n"
              << "Raw uint16 range: [" << scale_stats.raw_min << ", " << scale_stats.raw_max
              << "], median = " << std::setprecision(1) << scale_stats.raw_median << "\n"
              << "Metric range (m): [" << std::setprecision(3) << scale_stats.meters_min << ", "
              << scale_stats.meters_max << "], median = " << scale_stats.meters_median << " m\n";

    if (frame.has_groundtruth) {
      const Eigen::Vector3f t = frame.T_wc.block<3, 1>(0, 3);
      std::cout << "GT translation:   [" << t.x() << ", " << t.y() << ", " << t.z() << "] m\n";
    }
    std::cout << "\n";

    const kf::DepthMap depth_meters =
        kf::TumRgbdLoader::convertRawDepthToMeters(raw_depth, intrinsics.depth_scale);

    const auto t0 = std::chrono::steady_clock::now();
    const kf::SurfaceMeasurementPyramid pyramid =
        kf::SurfaceMeasurement::buildPyramid(depth_meters, intrinsics, config);
    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms =
        std::chrono::duration<double, std::milli>(t1 - t0).count();

    std::cout << "=== Stage 1 Surface Measurement Pyramid (CPU: "
              << std::setprecision(2) << elapsed_ms << " ms, bilateral="
              << (config.apply_bilateral ? "ON" : "OFF") << ") ===\n";

    std::filesystem::create_directories(out_dir);
    const std::filesystem::path out_path(out_dir);
    kf::Visualization::saveRgbPng(
        kf::Visualization::colorizeDepth(pyramid.raw_depth_meters),
        (out_path / "raw_depth.png").string());

    if (frame.has_rgb) {
      kf::Visualization::saveRgbPng(loader.loadRgb(frame_idx), (out_path / "rgb.png").string());
    }

    for (const auto& lvl : pyramid.levels) {
      const kf::PyramidLevelStats stats = kf::SurfaceMeasurement::computeLevelStats(lvl);
      const double valid_pct =
          100.0 * static_cast<double>(stats.valid_vertices) / static_cast<double>(stats.total_pixels);
      const double norm_pct =
          100.0 * static_cast<double>(stats.valid_normals) / static_cast<double>(stats.total_pixels);
      const double facing_pct =
          stats.valid_normals > 0
              ? 100.0 * static_cast<double>(stats.camera_facing_normals) /
                    static_cast<double>(stats.valid_normals)
              : 0.0;

      std::cout << "Level " << stats.level << " (" << stats.width << "x" << stats.height << "): "
                << "K=(fx=" << std::setprecision(1) << lvl.intrinsics.fx
                << ", fy=" << lvl.intrinsics.fy << ", cx=" << lvl.intrinsics.cx
                << ", cy=" << lvl.intrinsics.cy << ")\n"
                << "  Valid vertices: " << stats.valid_vertices << " (" << valid_pct << "%)"
                << " | Valid normals: " << stats.valid_normals << " (" << norm_pct << "%)\n"
                << "  Depth range:    [" << std::setprecision(3) << stats.min_depth_m << ", "
                << stats.max_depth_m << "] m, mean = " << stats.mean_depth_m << " m\n"
                << "  Normal norms:   [" << std::setprecision(5) << stats.min_normal_norm << ", "
                << stats.max_normal_norm << "] | Camera-facing: "
                << std::setprecision(2) << facing_pct << "%\n";

      int su = 0, sv = 0;
      if (findSamplePixel(lvl, su, sv)) {
        const Eigen::Vector3f& v_sample = lvl.vertices.at(su, sv);
        const Eigen::Vector3f& n_sample = lvl.normals.at(su, sv);
        std::cout << "  Sample (" << su << ", " << sv << "): V=[" << std::setprecision(3)
                  << v_sample.x() << ", " << v_sample.y() << ", " << v_sample.z() << "] m, N=["
                  << n_sample.x() << ", " << n_sample.y() << ", " << n_sample.z() << "]\n";
      }

      const std::string prefix = "level" + std::to_string(lvl.level) + "_";
      kf::Visualization::saveRgbPng(
          kf::Visualization::colorizeDepth(lvl.depth),
          (out_path / (prefix + "depth.png")).string());
      kf::Visualization::saveRgbPng(
          kf::Visualization::colorizeVertices(lvl.vertices),
          (out_path / (prefix + "vertices.png")).string());
      kf::Visualization::saveRgbPng(
          kf::Visualization::colorizeNormals(lvl.normals),
          (out_path / (prefix + "normals.png")).string());
    }

    std::cout << "\nSaved inspection visualizations to: " << out_path.string() << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
