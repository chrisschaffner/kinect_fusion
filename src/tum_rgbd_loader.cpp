#include "kf/tum_rgbd_loader.hpp"
#include "freeimage_guard.hpp"

#include <Eigen/Geometry>
#include <FreeImage.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace kf {
namespace {

namespace fs = std::filesystem;

/// Finds index of entry in sorted timestamped sequence closest to target_ts within max_diff.
template <typename EntryT>
int findNearestTimestamp(const std::vector<EntryT>& entries,
                         double target_ts,
                         double max_diff) {
  if (entries.empty()) {
    return -1;
  }
  auto it = std::lower_bound(
      entries.begin(), entries.end(), target_ts,
      [](const EntryT& entry, double ts) { return entry.timestamp < ts; });

  int best_idx = -1;
  double best_diff = max_diff;

  if (it != entries.end()) {
    double diff = std::abs(it->timestamp - target_ts);
    if (diff <= best_diff) {
      best_diff = diff;
      best_idx = static_cast<int>(std::distance(entries.begin(), it));
    }
  }
  if (it != entries.begin()) {
    auto prev = std::prev(it);
    double diff = std::abs(prev->timestamp - target_ts);
    if (diff <= best_diff) {
      best_idx = static_cast<int>(std::distance(entries.begin(), prev));
    }
  }
  return best_idx;
}

struct FibitmapPtr {
  FIBITMAP* ptr = nullptr;
  ~FibitmapPtr() {
    if (ptr != nullptr) {
      FreeImage_Unload(ptr);
    }
  }
  FibitmapPtr() = default;
  explicit FibitmapPtr(FIBITMAP* p) : ptr(p) {}
  FibitmapPtr(const FibitmapPtr&) = delete;
  FibitmapPtr& operator=(const FibitmapPtr&) = delete;
};

}  // namespace

TumRgbdLoader::TumRgbdLoader(std::string dataset_dir, CameraIntrinsics intrinsics)
    : dataset_dir_(std::move(dataset_dir)), intrinsics_(intrinsics) {}

CameraIntrinsics TumRgbdLoader::inferIntrinsicsFromPath(const std::string& dataset_dir) {
  if (dataset_dir.find("freiburg2") != std::string::npos ||
      dataset_dir.find("fr2") != std::string::npos) {
    return CameraIntrinsics::freiburg2();
  }
  if (dataset_dir.find("freiburg3") != std::string::npos ||
      dataset_dir.find("fr3") != std::string::npos) {
    return CameraIntrinsics::freiburg3();
  }
  return CameraIntrinsics::freiburg1();
}

std::vector<TimestampedFile> TumRgbdLoader::parseFileList(const std::string& txt_path) {
  std::ifstream in(txt_path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open TUM index file: " + txt_path);
  }

  std::vector<TimestampedFile> entries;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream iss(line);
    TimestampedFile item;
    if (iss >> item.timestamp >> item.relative_path) {
      entries.push_back(std::move(item));
    }
  }
  return entries;
}

std::vector<GroundTruthPose> TumRgbdLoader::parseGroundTruth(const std::string& txt_path) {
  std::ifstream in(txt_path);
  if (!in.is_open()) {
    throw std::runtime_error("Failed to open groundtruth file: " + txt_path);
  }

  std::vector<GroundTruthPose> poses;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty() || line[0] == '#') {
      continue;
    }
    std::istringstream iss(line);
    double ts = 0.0;
    float tx = 0.0f, ty = 0.0f, tz = 0.0f;
    float qx = 0.0f, qy = 0.0f, qz = 0.0f, qw = 1.0f;
    if (iss >> ts >> tx >> ty >> tz >> qx >> qy >> qz >> qw) {
      GroundTruthPose gt;
      gt.timestamp = ts;
      Eigen::Quaternionf q(qw, qx, qy, qz);
      q.normalize();
      gt.T_wc.setIdentity();
      gt.T_wc.block<3, 3>(0, 0) = q.toRotationMatrix();
      gt.T_wc.block<3, 1>(0, 3) = Eigen::Vector3f(tx, ty, tz);
      poses.push_back(gt);
    }
  }
  return poses;
}

void TumRgbdLoader::loadIndex(double max_association_diff_sec) {
  const fs::path root(dataset_dir_);
  const fs::path depth_txt = root / "depth.txt";
  auto depth_entries = parseFileList(depth_txt.string());
  if (depth_entries.empty()) {
    throw std::runtime_error("No depth entries found in: " + depth_txt.string());
  }

  std::vector<TimestampedFile> rgb_entries;
  const fs::path rgb_txt = root / "rgb.txt";
  if (fs::exists(rgb_txt)) {
    rgb_entries = parseFileList(rgb_txt.string());
  }

  std::vector<GroundTruthPose> gt_entries;
  const fs::path gt_txt = root / "groundtruth.txt";
  if (fs::exists(gt_txt)) {
    gt_entries = parseGroundTruth(gt_txt.string());
  }

  frames_.clear();
  frames_.reserve(depth_entries.size());

  for (std::size_t i = 0; i < depth_entries.size(); ++i) {
    TumFrame frame;
    frame.index = i;
    frame.depth_timestamp = depth_entries[i].timestamp;
    frame.depth_path = (root / depth_entries[i].relative_path).string();

    const int rgb_idx = findNearestTimestamp(rgb_entries, frame.depth_timestamp, max_association_diff_sec);
    if (rgb_idx >= 0) {
      frame.has_rgb = true;
      frame.rgb_timestamp = rgb_entries[static_cast<std::size_t>(rgb_idx)].timestamp;
      frame.rgb_path = (root / rgb_entries[static_cast<std::size_t>(rgb_idx)].relative_path).string();
    }

    const int gt_idx = findNearestTimestamp(gt_entries, frame.depth_timestamp, max_association_diff_sec);
    if (gt_idx >= 0) {
      frame.has_groundtruth = true;
      frame.gt_timestamp = gt_entries[static_cast<std::size_t>(gt_idx)].timestamp;
      frame.T_wc = gt_entries[static_cast<std::size_t>(gt_idx)].T_wc;
    }

    frames_.push_back(std::move(frame));
  }
}

RawDepthImage TumRgbdLoader::loadRawDepthPng(const std::string& file_path) {
  detail::ensureFreeImageInit();

  FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(file_path.c_str(), 0);
  if (fif == FIF_UNKNOWN) {
    fif = FreeImage_GetFIFFromFilename(file_path.c_str());
  }
  if (fif == FIF_UNKNOWN || !FreeImage_FIFSupportsReading(fif)) {
    throw std::runtime_error("Unsupported or unreadable depth image format: " + file_path);
  }

  FibitmapPtr dib(FreeImage_Load(fif, file_path.c_str(), 0));
  if (dib.ptr == nullptr) {
    throw std::runtime_error("FreeImage failed to load depth image: " + file_path);
  }

  const FREE_IMAGE_TYPE image_type = FreeImage_GetImageType(dib.ptr);
  const unsigned width = FreeImage_GetWidth(dib.ptr);
  const unsigned height = FreeImage_GetHeight(dib.ptr);
  const unsigned bpp = FreeImage_GetBPP(dib.ptr);

  if (image_type != FIT_UINT16 || bpp != 16) {
    throw std::runtime_error("Expected 16-bit uint16 PNG depth image, got type=" +
                             std::to_string(static_cast<int>(image_type)) +
                             " bpp=" + std::to_string(bpp) + " for: " + file_path);
  }

  RawDepthImage out(static_cast<int>(width), static_cast<int>(height), 0);
  // FreeImage stores scanlines bottom-up; flip vertically for top-down (v=0 at top).
  for (unsigned v = 0; v < height; ++v) {
    const auto* src_row = reinterpret_cast<const std::uint16_t*>(
        FreeImage_GetScanLine(dib.ptr, static_cast<int>(height - 1 - v)));
    std::copy(src_row, src_row + width, &out.at(0, static_cast<int>(v)));
  }
  return out;
}

RgbImage TumRgbdLoader::loadRgbImage(const std::string& file_path) {
  detail::ensureFreeImageInit();

  FREE_IMAGE_FORMAT fif = FreeImage_GetFileType(file_path.c_str(), 0);
  if (fif == FIF_UNKNOWN) {
    fif = FreeImage_GetFIFFromFilename(file_path.c_str());
  }
  if (fif == FIF_UNKNOWN || !FreeImage_FIFSupportsReading(fif)) {
    throw std::runtime_error("Unsupported or unreadable RGB image format: " + file_path);
  }

  FibitmapPtr raw_dib(FreeImage_Load(fif, file_path.c_str(), 0));
  if (raw_dib.ptr == nullptr) {
    throw std::runtime_error("FreeImage failed to load RGB image: " + file_path);
  }

  FibitmapPtr rgb24(FreeImage_ConvertTo24Bits(raw_dib.ptr));
  if (rgb24.ptr == nullptr) {
    throw std::runtime_error("Failed to convert RGB image to 24-bit: " + file_path);
  }

  const unsigned width = FreeImage_GetWidth(rgb24.ptr);
  const unsigned height = FreeImage_GetHeight(rgb24.ptr);
  RgbImage out(static_cast<int>(width), static_cast<int>(height));

  for (unsigned v = 0; v < height; ++v) {
    const BYTE* row = FreeImage_GetScanLine(rgb24.ptr, static_cast<int>(height - 1 - v));
    for (unsigned u = 0; u < width; ++u) {
      const BYTE* px = row + u * 3;
      out.at(static_cast<int>(u), static_cast<int>(v)) = {
          px[FI_RGBA_RED], px[FI_RGBA_GREEN], px[FI_RGBA_BLUE]};
    }
  }
  return out;
}

RawDepthImage TumRgbdLoader::loadRawDepth(std::size_t frame_idx) const {
  if (frame_idx >= frames_.size()) {
    throw std::out_of_range("Frame index out of range in TumRgbdLoader::loadRawDepth");
  }
  return loadRawDepthPng(frames_[frame_idx].depth_path);
}

DepthMap TumRgbdLoader::convertRawDepthToMeters(const RawDepthImage& raw,
                                                float depth_scale,
                                                float min_depth_m,
                                                float max_depth_m) {
  DepthMap meters(raw.width, raw.height, 0.0f);
  const float inv_scale = 1.0f / depth_scale;
  for (std::size_t i = 0; i < raw.data.size(); ++i) {
    const std::uint16_t val = raw.data[i];
    if (val == 0) {
      continue;
    }
    const float d = static_cast<float>(val) * inv_scale;
    if (d >= min_depth_m && d <= max_depth_m) {
      meters.data[i] = d;
    }
  }
  return meters;
}

DepthMap TumRgbdLoader::loadDepthMeters(std::size_t frame_idx,
                                        float min_depth_m,
                                        float max_depth_m) const {
  const RawDepthImage raw = loadRawDepth(frame_idx);
  return convertRawDepthToMeters(raw, intrinsics_.depth_scale, min_depth_m, max_depth_m);
}

RgbImage TumRgbdLoader::loadRgb(std::size_t frame_idx) const {
  if (frame_idx >= frames_.size()) {
    throw std::out_of_range("Frame index out of range in TumRgbdLoader::loadRgb");
  }
  if (!frames_[frame_idx].has_rgb) {
    throw std::runtime_error("No associated RGB image for frame " + std::to_string(frame_idx));
  }
  return loadRgbImage(frames_[frame_idx].rgb_path);
}

DepthScaleStats TumRgbdLoader::computeDepthStats(const RawDepthImage& raw, float depth_scale) {
  DepthScaleStats stats;
  stats.total_pixels = raw.size();
  if (stats.total_pixels == 0) {
    return stats;
  }

  std::vector<std::uint16_t> valid;
  valid.reserve(stats.total_pixels);
  std::uint16_t min_v = std::numeric_limits<std::uint16_t>::max();
  std::uint16_t max_v = 0;

  for (std::uint16_t v : raw.data) {
    if (v == 0) {
      continue;
    }
    valid.push_back(v);
    min_v = std::min(min_v, v);
    max_v = std::max(max_v, v);
  }

  stats.valid_pixels = valid.size();
  if (valid.empty()) {
    return stats;
  }

  const std::size_t mid = valid.size() / 2;
  std::nth_element(valid.begin(), valid.begin() + static_cast<std::ptrdiff_t>(mid), valid.end());
  double med_raw = static_cast<double>(valid[mid]);
  if (valid.size() % 2 == 0) {
    const auto max_lower = *std::max_element(
        valid.begin(), valid.begin() + static_cast<std::ptrdiff_t>(mid));
    med_raw = 0.5 * (med_raw + static_cast<double>(max_lower));
  }

  stats.raw_min = min_v;
  stats.raw_max = max_v;
  stats.raw_median = med_raw;
  stats.meters_min = static_cast<float>(min_v) / depth_scale;
  stats.meters_max = static_cast<float>(max_v) / depth_scale;
  stats.meters_median = med_raw / static_cast<double>(depth_scale);
  return stats;
}

}  // namespace kf
