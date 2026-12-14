#pragma once

#include "kf/types.hpp"

#include <Eigen/Core>

#include <cstddef>
#include <string>
#include <vector>

namespace kf {

/// Single timestamped file entry from TUM RGB-D rgb.txt or depth.txt.
struct TimestampedFile {
  double timestamp = 0.0;
  std::string relative_path;
};

/// Single ground-truth camera pose from TUM RGB-D groundtruth.txt.
struct GroundTruthPose {
  double timestamp = 0.0;
  Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
};

/// Associated TUM RGB-D frame metadata for a depth frame.
struct TumFrame {
  std::size_t index = 0;
  double depth_timestamp = 0.0;
  std::string depth_path;

  bool has_rgb = false;
  double rgb_timestamp = 0.0;
  std::string rgb_path;

  bool has_groundtruth = false;
  double gt_timestamp = 0.0;
  Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();
};

/// Summary statistics for raw and metric depth verification.
struct DepthScaleStats {
  std::size_t total_pixels = 0;
  std::size_t valid_pixels = 0;
  std::uint16_t raw_min = 0;
  std::uint16_t raw_max = 0;
  double raw_median = 0.0;
  float meters_min = 0.0f;
  float meters_max = 0.0f;
  double meters_median = 0.0;
};

/// Loader for TUM RGB-D benchmark sequences using FreeImage for image I/O.
class TumRgbdLoader {
 public:
  /// Constructs a loader for a TUM RGB-D dataset root directory.
  explicit TumRgbdLoader(std::string dataset_dir,
                         CameraIntrinsics intrinsics = CameraIntrinsics::freiburg1());

  /// Infers default TUM intrinsics (fr1/fr2/fr3) from dataset directory name.
  static CameraIntrinsics inferIntrinsicsFromPath(const std::string& dataset_dir);

  /// Parses depth.txt (and rgb.txt, groundtruth.txt if present) and associates timestamps.
  /// Throws std::runtime_error if depth.txt cannot be opened or contains no entries.
  void loadIndex(double max_association_diff_sec = 0.02);

  /// Loads a 16-bit PNG depth image at frame_idx using FreeImage (top-down row-major).
  RawDepthImage loadRawDepth(std::size_t frame_idx) const;

  /// Loads and scales a depth frame to metric depth in meters (invalid pixels -> 0.0f).
  DepthMap loadDepthMeters(std::size_t frame_idx,
                           float min_depth_m = 0.1f,
                           float max_depth_m = 8.0f) const;

  /// Loads the associated RGB image (if available) as top-down RGB8.
  RgbImage loadRgb(std::size_t frame_idx) const;

  /// Loads any 16-bit grayscale PNG depth image from disk via FreeImage.
  static RawDepthImage loadRawDepthPng(const std::string& file_path);

  /// Loads any 8-bit/24-bit/32-bit color image from disk via FreeImage as RGB8.
  static RgbImage loadRgbImage(const std::string& file_path);

  /// Converts raw uint16 depth units to metric depth in meters using depth_scale.
  static DepthMap convertRawDepthToMeters(const RawDepthImage& raw,
                                          float depth_scale = 5000.0f,
                                          float min_depth_m = 0.1f,
                                          float max_depth_m = 8.0f);

  /// Computes raw uint16 and metric depth statistics for scale verification.
  static DepthScaleStats computeDepthStats(const RawDepthImage& raw, float depth_scale = 5000.0f);

  const std::string& datasetDir() const { return dataset_dir_; }
  const CameraIntrinsics& intrinsics() const { return intrinsics_; }
  const std::vector<TumFrame>& frames() const { return frames_; }
  std::size_t numFrames() const { return frames_.size(); }

 private:
  static std::vector<TimestampedFile> parseFileList(const std::string& txt_path);
  static std::vector<GroundTruthPose> parseGroundTruth(const std::string& txt_path);

  std::string dataset_dir_;
  CameraIntrinsics intrinsics_;
  std::vector<TumFrame> frames_;
};

}  // namespace kf
