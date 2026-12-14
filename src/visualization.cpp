#include "kf/visualization.hpp"
#include "freeimage_guard.hpp"

#include <FreeImage.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kf {
namespace {

struct FibitmapPtr {
  FIBITMAP* ptr = nullptr;
  ~FibitmapPtr() {
    if (ptr != nullptr) {
      FreeImage_Unload(ptr);
    }
  }
  explicit FibitmapPtr(FIBITMAP* p) : ptr(p) {}
  FibitmapPtr(const FibitmapPtr&) = delete;
  FibitmapPtr& operator=(const FibitmapPtr&) = delete;
};

std::uint8_t floatToByte(float x) {
  const float clamped = std::clamp(x, 0.0f, 1.0f);
  return static_cast<std::uint8_t>(std::lround(clamped * 255.0f));
}

/// Simple perceptually clear Jet-like colormap for t in [0, 1].
std::array<std::uint8_t, 3> colormapJet(float t) {
  const float c = std::clamp(t, 0.0f, 1.0f);
  const float r = std::clamp(1.5f - std::abs(4.0f * c - 3.0f), 0.0f, 1.0f);
  const float g = std::clamp(1.5f - std::abs(4.0f * c - 2.0f), 0.0f, 1.0f);
  const float b = std::clamp(1.5f - std::abs(4.0f * c - 1.0f), 0.0f, 1.0f);
  return {floatToByte(r), floatToByte(g), floatToByte(b)};
}

}  // namespace

void Visualization::saveRgbPng(const RgbImage& image, const std::string& file_path) {
  if (image.empty()) {
    throw std::invalid_argument("Cannot save empty RgbImage");
  }
  detail::ensureFreeImageInit();

  FibitmapPtr dib(FreeImage_Allocate(image.width, image.height, 24));
  if (dib.ptr == nullptr) {
    throw std::runtime_error("FreeImage_Allocate failed for RGB image");
  }

  for (int v = 0; v < image.height; ++v) {
    BYTE* row = FreeImage_GetScanLine(dib.ptr, image.height - 1 - v);
    for (int u = 0; u < image.width; ++u) {
      const auto& rgb = image.at(u, v);
      BYTE* px = row + u * 3;
      px[FI_RGBA_RED] = rgb[0];
      px[FI_RGBA_GREEN] = rgb[1];
      px[FI_RGBA_BLUE] = rgb[2];
    }
  }

  if (!FreeImage_Save(FIF_PNG, dib.ptr, file_path.c_str(), 0)) {
    throw std::runtime_error("FreeImage_Save failed for: " + file_path);
  }
}

void Visualization::saveRawDepthPng(const RawDepthImage& raw_depth, const std::string& file_path) {
  if (raw_depth.empty()) {
    throw std::invalid_argument("Cannot save empty RawDepthImage");
  }
  detail::ensureFreeImageInit();

  FibitmapPtr dib(FreeImage_AllocateT(FIT_UINT16, raw_depth.width, raw_depth.height, 16));
  if (dib.ptr == nullptr) {
    throw std::runtime_error("FreeImage_AllocateT failed for uint16 image");
  }

  for (int v = 0; v < raw_depth.height; ++v) {
    auto* row = reinterpret_cast<std::uint16_t*>(
        FreeImage_GetScanLine(dib.ptr, raw_depth.height - 1 - v));
    const std::uint16_t* src = &raw_depth.at(0, v);
    std::copy(src, src + raw_depth.width, row);
  }

  if (!FreeImage_Save(FIF_PNG, dib.ptr, file_path.c_str(), 0)) {
    throw std::runtime_error("FreeImage_Save failed for: " + file_path);
  }
}

RgbImage Visualization::colorizeDepth(const DepthMap& depth_meters,
                                      float min_depth_m,
                                      float max_depth_m) {
  RgbImage out(depth_meters.width, depth_meters.height, {0, 0, 0});
  const float range = std::max(max_depth_m - min_depth_m, 1e-4f);
  for (std::size_t i = 0; i < depth_meters.data.size(); ++i) {
    const float d = depth_meters.data[i];
    if (!isValidDepth(d)) {
      continue;
    }
    out.data[i] = colormapJet((d - min_depth_m) / range);
  }
  return out;
}

RgbImage Visualization::colorizeNormals(const NormalMap& normals) {
  RgbImage out(normals.width, normals.height, {0, 0, 0});
  for (std::size_t i = 0; i < normals.data.size(); ++i) {
    const Eigen::Vector3f& n = normals.data[i];
    if (!isValidNormal(n)) {
      continue;
    }
    out.data[i] = {
        floatToByte(0.5f * n.x() + 0.5f),
        floatToByte(0.5f * n.y() + 0.5f),
        floatToByte(0.5f * n.z() + 0.5f),
    };
  }
  return out;
}

RgbImage Visualization::colorizeVertices(const VertexMap& vertices,
                                         float max_xy_m,
                                         float max_z_m) {
  RgbImage out(vertices.width, vertices.height, {0, 0, 0});
  for (std::size_t i = 0; i < vertices.data.size(); ++i) {
    const Eigen::Vector3f& p = vertices.data[i];
    if (!isValidVertex(p)) {
      continue;
    }
    out.data[i] = {
        floatToByte(0.5f + 0.5f * (p.x() / max_xy_m)),
        floatToByte(0.5f + 0.5f * (p.y() / max_xy_m)),
        floatToByte(p.z() / max_z_m),
    };
  }
  return out;
}

}  // namespace kf
