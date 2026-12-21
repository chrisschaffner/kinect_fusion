#include "kf/marching_cubes.hpp"
#include "kf/pose_estimation.hpp"
#include "kf/surface_measurement.hpp"
#include "kf/tsdf_volume.hpp"
#include "kf/tum_rgbd_loader.hpp"

#include <Eigen/Geometry>
#include <Eigen/LU>

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

namespace {

void printUsage(const char* prog) {
  std::cout << "Usage: " << prog << " [options]\n"
            << "Options:\n"
            << "  --dataset <dir>    Path to TUM RGB-D sequence (default: data/rgbd_dataset_freiburg1_xyz)\n"
            << "  --frames <n>       Number of frames to process (default: 200)\n"
            << "  --resolution <n>   TSDF voxels per axis (default: 256)\n"
            << "  --size <m>         TSDF volume edge length in meters (default: 2.5)\n"
            << "  --out <dir>        Output directory (default: output/week2)\n"
            << "  --help             Show this help\n";
}

double msSince(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

/// Writes one pose as a TUM trajectory line: timestamp tx ty tz qx qy qz qw.
void writeTumPose(std::ofstream& out, double timestamp, const Eigen::Matrix4f& T) {
  const Eigen::Quaternionf q(Eigen::Matrix3f(T.topLeftCorner<3, 3>()));
  out << std::fixed << std::setprecision(6) << timestamp << " " << T(0, 3) << " " << T(1, 3)
      << " " << T(2, 3) << " " << q.x() << " " << q.y() << " " << q.z() << " " << q.w() << "\n";
}

float rotationDeg(const Eigen::Matrix4f& T) {
  return Eigen::AngleAxisf(Eigen::Matrix3f(T.topLeftCorner<3, 3>())).angle() * 180.0f / 3.14159265f;
}

float median(std::vector<float> v) {
  if (v.empty()) {
    return 0.0f;
  }
  std::nth_element(v.begin(), v.begin() + static_cast<long>(v.size() / 2), v.end());
  return v[v.size() / 2];
}

}  // namespace

int main(int argc, char** argv) {
  std::string dataset_dir = "data/rgbd_dataset_freiburg1_xyz";
  std::size_t num_frames = 200;
  std::string out_dir = "output/week2";
  kf::TsdfConfig tsdf_config;
  tsdf_config.size_m = 2.5f;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--dataset" && i + 1 < argc) {
      dataset_dir = argv[++i];
    } else if (arg == "--frames" && i + 1 < argc) {
      num_frames = static_cast<std::size_t>(std::stoul(argv[++i]));
    } else if (arg == "--resolution" && i + 1 < argc) {
      tsdf_config.resolution = std::stoi(argv[++i]);
    } else if (arg == "--size" && i + 1 < argc) {
      tsdf_config.size_m = std::stof(argv[++i]);
    } else if (arg == "--out" && i + 1 < argc) {
      out_dir = argv[++i];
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
    num_frames = std::min(num_frames, loader.numFrames());
    if (num_frames < 2 || !loader.frames()[0].has_groundtruth) {
      std::cerr << "Need at least 2 frames and ground truth for frame 0\n";
      return 1;
    }

    std::filesystem::create_directories(out_dir);
    const std::filesystem::path out_path(out_dir);
    std::ofstream traj_icp(out_path / "trajectory_icp.txt");
    std::ofstream traj_gt(out_path / "trajectory_gt.txt");
    std::ofstream stats_csv(out_path / "icp_stats.csv");
    stats_csv << "frame,level,iteration,inliers,rmse_m,eigenvalue_ratio,valid\n";

    // Place the volume in front of the first camera, starting 0.2 m from it.
    const Eigen::Matrix4f& T_wc0 = loader.frames()[0].T_wc;
    const Eigen::Vector3f center_c(0.0f, 0.0f, 0.2f + 0.5f * tsdf_config.size_m);
    const Eigen::Vector3f center_w = (T_wc0 * center_c.homogeneous()).head<3>();
    kf::TsdfVolume volume(tsdf_config,
                          center_w - Eigen::Vector3f::Constant(0.5f * tsdf_config.size_m));

    std::cout << "=== Week 2: TSDF integration (GT poses) + frame-to-frame ICP ===\n"
              << "Dataset:          " << loader.datasetDir() << "\n"
              << "Frames:           " << num_frames << "\n"
              << "TSDF volume:      " << tsdf_config.resolution << "^3, " << tsdf_config.size_m
              << " m, voxel " << volume.voxelSize() * 1000.0f << " mm, mu "
              << tsdf_config.truncation_m * 1000.0f << " mm\n\n";

    double ms_pyramid = 0.0, ms_icp = 0.0, ms_integrate = 0.0;
    std::size_t integrated = 0, invalid = 0;
    std::vector<float> rel_t_err, rel_r_err;

    Eigen::Matrix4f T_icp = T_wc0;
    kf::SurfaceMeasurementPyramid prev;
    for (std::size_t k = 0; k < num_frames; ++k) {
      const kf::TumFrame& frame = loader.frames()[k];
      const kf::DepthMap depth = loader.loadDepthMeters(k);

      auto t0 = std::chrono::steady_clock::now();
      kf::SurfaceMeasurementPyramid cur = kf::SurfaceMeasurement::buildPyramid(depth, intrinsics);
      ms_pyramid += msSince(t0);

      if (k > 0) {
        const Eigen::Matrix4f T_prev = T_icp;
        t0 = std::chrono::steady_clock::now();
        const kf::IcpResult res = kf::PoseEstimation::estimatePose(
            cur, kf::PoseEstimation::toWorldModel(prev, T_prev), T_prev, T_prev);
        ms_icp += msSince(t0);
        T_icp = res.T_wc;
        invalid += res.valid ? 0 : 1;
        for (const kf::IcpIterationStats& s : res.stats) {
          stats_csv << k << "," << s.level << "," << s.iteration << "," << s.inliers << ","
                    << s.rmse_m << "," << s.eigenvalue_ratio << "," << res.valid << "\n";
        }

        const kf::TumFrame& prev_frame = loader.frames()[k - 1];
        if (frame.has_groundtruth && prev_frame.has_groundtruth) {
          const Eigen::Matrix4f rel_gt = prev_frame.T_wc.inverse() * frame.T_wc;
          const Eigen::Matrix4f rel_icp = T_prev.inverse() * T_icp;
          const Eigen::Matrix4f err = rel_gt.inverse() * rel_icp;
          rel_t_err.push_back(err.topRightCorner<3, 1>().norm());
          rel_r_err.push_back(rotationDeg(err));
        }
      }
      writeTumPose(traj_icp, frame.depth_timestamp, T_icp);
      prev = std::move(cur);

      if (frame.has_groundtruth) {
        writeTumPose(traj_gt, frame.depth_timestamp, frame.T_wc);
        t0 = std::chrono::steady_clock::now();
        volume.integrate(depth, intrinsics, frame.T_wc);
        ms_integrate += msSince(t0);
        ++integrated;
      }
    }

    auto t0 = std::chrono::steady_clock::now();
    const kf::TriangleMesh mesh = kf::MarchingCubes::extract(volume);
    const double ms_mesh = msSince(t0);
    kf::MarchingCubes::writePly(mesh, (out_path / "mesh_gt_poses.ply").string());

    const std::size_t last = num_frames - 1;
    const double n_icp = static_cast<double>(num_frames - 1);

    std::cout << std::fixed << std::setprecision(1)
              << "=== Timings (CPU, mean per frame) ===\n"
              << "Surface measurement: " << ms_pyramid / static_cast<double>(num_frames) << " ms\n"
              << "ICP:                 " << ms_icp / n_icp << " ms\n"
              << "TSDF integration:    " << ms_integrate / static_cast<double>(integrated) << " ms\n"
              << "Marching Cubes:      " << ms_mesh << " ms (once)\n\n"
              << "=== Frame-to-frame ICP vs ground truth ===\n"
              << "Rejected frames:     " << invalid << " / " << num_frames - 1 << "\n";
    if (!rel_t_err.empty()) {
      std::cout << "Relative error:      median " << median(rel_t_err) * 1000.0f << " mm / "
                << std::setprecision(2) << median(rel_r_err) << " deg, max " << std::setprecision(1)
                << *std::max_element(rel_t_err.begin(), rel_t_err.end()) * 1000.0f << " mm / "
                << std::setprecision(2) << *std::max_element(rel_r_err.begin(), rel_r_err.end())
                << " deg\n";
    }
    if (loader.frames()[last].has_groundtruth) {
      const Eigen::Matrix4f drift = loader.frames()[last].T_wc.inverse() * T_icp;
      std::cout << "Drift at frame " << last << ":  " << std::setprecision(1)
                << drift.topRightCorner<3, 1>().norm() * 1000.0f << " mm / "
                << std::setprecision(2) << rotationDeg(drift) << " deg\n";
    }
    std::cout << "\nMesh:                " << mesh.vertices.size() << " vertices, " << mesh.faces.size()
              << " faces (" << integrated << " frames fused)\n"
              << "Saved mesh_gt_poses.ply, trajectory_{icp,gt}.txt, icp_stats.csv to: "
              << out_path.string() << "\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "Error: " << e.what() << "\n";
    return 1;
  }
}
