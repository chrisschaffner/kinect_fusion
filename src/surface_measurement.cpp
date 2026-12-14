#include "kf/surface_measurement.hpp"

#include <Eigen/Geometry>

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace kf {

DepthMap SurfaceMeasurement::bilateralFilter(const DepthMap& depth_meters,
                                             int radius,
                                             float sigma_spatial,
                                             float sigma_range) {
  if (depth_meters.empty()) {
    return {};
  }
  if (radius < 0 || sigma_spatial <= 0.0f || sigma_range <= 0.0f) {
    throw std::invalid_argument("Invalid bilateral filter parameters");
  }

  const int w = depth_meters.width;
  const int h = depth_meters.height;
  DepthMap filtered(w, h, 0.0f);

  const int ksize = 2 * radius + 1;
  std::vector<float> spatial_weights(static_cast<std::size_t>(ksize) * static_cast<std::size_t>(ksize));
  const float inv_two_sigma_s2 = 0.5f / (sigma_spatial * sigma_spatial);
  for (int dv = -radius; dv <= radius; ++dv) {
    for (int du = -radius; du <= radius; ++du) {
      const float d2 = static_cast<float>(du * du + dv * dv);
      spatial_weights[static_cast<std::size_t>(dv + radius) * static_cast<std::size_t>(ksize) +
                      static_cast<std::size_t>(du + radius)] =
          std::exp(-d2 * inv_two_sigma_s2);
    }
  }

  const float inv_two_sigma_r2 = 0.5f / (sigma_range * sigma_range);

  for (int v = 0; v < h; ++v) {
    const int v_min = std::max(0, v - radius);
    const int v_max = std::min(h - 1, v + radius);
    for (int u = 0; u < w; ++u) {
      const float center_d = depth_meters.at(u, v);
      if (!isValidDepth(center_d)) {
        continue;
      }

      const int u_min = std::max(0, u - radius);
      const int u_max = std::min(w - 1, u + radius);

      float weight_sum = 0.0f;
      float depth_sum = 0.0f;

      for (int qv = v_min; qv <= v_max; ++qv) {
        const std::size_t row_off =
            static_cast<std::size_t>(qv - v + radius) * static_cast<std::size_t>(ksize);
        for (int qu = u_min; qu <= u_max; ++qu) {
          const float sample_d = depth_meters.at(qu, qv);
          if (!isValidDepth(sample_d)) {
            continue;
          }
          const float diff = sample_d - center_d;
          const float ws = spatial_weights[row_off + static_cast<std::size_t>(qu - u + radius)];
          const float wr = std::exp(-(diff * diff) * inv_two_sigma_r2);
          const float w_total = ws * wr;

          weight_sum += w_total;
          depth_sum += w_total * sample_d;
        }
      }

      if (weight_sum > 0.0f) {
        filtered.at(u, v) = depth_sum / weight_sum;
      }
    }
  }

  return filtered;
}

DepthMap SurfaceMeasurement::downsampleDepthEdgeAware(const DepthMap& src, float sigma_range) {
  if (src.width < 2 || src.height < 2) {
    return {};
  }
  const int dst_w = src.width / 2;
  const int dst_h = src.height / 2;
  const float max_diff = 3.0f * sigma_range;

  DepthMap dst(dst_w, dst_h, 0.0f);

  for (int v = 0; v < dst_h; ++v) {
    const int sv = 2 * v;
    for (int u = 0; u < dst_w; ++u) {
      const int su = 2 * u;

      const float candidates[4] = {
          src.at(su, sv),
          src.at(su + 1, sv),
          src.at(su, sv + 1),
          src.at(su + 1, sv + 1),
      };

      // Use the top-left valid sample (matching KinectFusion Eq. 5) or first valid sample in the 2x2 block.
      float ref_depth = 0.0f;
      bool found_ref = false;
      for (float d : candidates) {
        if (isValidDepth(d)) {
          ref_depth = d;
          found_ref = true;
          break;
        }
      }
      if (!found_ref) {
        continue;
      }

      float sum = 0.0f;
      int count = 0;
      for (float d : candidates) {
        if (isValidDepth(d) && std::abs(d - ref_depth) <= max_diff) {
          sum += d;
          ++count;
        }
      }

      if (count > 0) {
        dst.at(u, v) = sum / static_cast<float>(count);
      }
    }
  }

  return dst;
}

VertexMap SurfaceMeasurement::computeVertexMap(const DepthMap& depth_meters,
                                               const CameraIntrinsics& intrinsics) {
  VertexMap vertices(depth_meters.width, depth_meters.height, Eigen::Vector3f::Zero());
  const float inv_fx = 1.0f / intrinsics.fx;
  const float inv_fy = 1.0f / intrinsics.fy;

  for (int v = 0; v < depth_meters.height; ++v) {
    const float y_norm = (static_cast<float>(v) - intrinsics.cy) * inv_fy;
    for (int u = 0; u < depth_meters.width; ++u) {
      const float z = depth_meters.at(u, v);
      if (!isValidDepth(z)) {
        continue;
      }
      const float x_norm = (static_cast<float>(u) - intrinsics.cx) * inv_fx;
      vertices.at(u, v) = Eigen::Vector3f(z * x_norm, z * y_norm, z);
    }
  }
  return vertices;
}

NormalMap SurfaceMeasurement::computeNormalMap(const VertexMap& vertices) {
  NormalMap normals(vertices.width, vertices.height, Eigen::Vector3f::Zero());
  if (vertices.width < 2 || vertices.height < 2) {
    return normals;
  }

  constexpr float kMinCrossNorm = 1e-6f;

  for (int v = 0; v < vertices.height - 1; ++v) {
    for (int u = 0; u < vertices.width - 1; ++u) {
      const Eigen::Vector3f& vc = vertices.at(u, v);
      const Eigen::Vector3f& vr = vertices.at(u + 1, v);
      const Eigen::Vector3f& vd = vertices.at(u, v + 1);
      if (!isValidVertex(vc) || !isValidVertex(vr) || !isValidVertex(vd)) {
        continue;
      }

      const Eigen::Vector3f dx = vr - vc;
      const Eigen::Vector3f dy = vd - vc;
      // dy x dx points toward the camera (-z in right-handed +z-forward camera frame).
      Eigen::Vector3f n = dy.cross(dx);
      const float norm = n.norm();
      if (norm <= kMinCrossNorm || !std::isfinite(norm)) {
        continue;
      }
      n /= norm;
      // Ensure consistent outward orientation facing the camera origin.
      if (n.dot(vc) > 0.0f) {
        n = -n;
      }
      normals.at(u, v) = n;
    }
  }

  return normals;
}

SurfaceMeasurementPyramid SurfaceMeasurement::buildPyramid(
    const DepthMap& raw_depth_meters,
    const CameraIntrinsics& base_intrinsics,
    const SurfaceMeasurementConfig& config) {
  if (config.num_levels <= 0) {
    throw std::invalid_argument("SurfaceMeasurementConfig::num_levels must be >= 1");
  }
  if (raw_depth_meters.width != base_intrinsics.width ||
      raw_depth_meters.height != base_intrinsics.height) {
    throw std::invalid_argument("Depth map dimensions do not match base_intrinsics");
  }

  SurfaceMeasurementPyramid pyramid;
  pyramid.raw_depth_meters = raw_depth_meters;
  pyramid.levels.resize(static_cast<std::size_t>(config.num_levels));

  DepthMap level0_depth =
      config.apply_bilateral
          ? bilateralFilter(raw_depth_meters, config.bilateral_radius,
                            config.sigma_spatial, config.sigma_range)
          : raw_depth_meters;

  CameraIntrinsics cur_intrinsics = base_intrinsics;
  DepthMap cur_depth = std::move(level0_depth);

  for (int l = 0; l < config.num_levels; ++l) {
    PyramidLevel& lvl = pyramid.levels[static_cast<std::size_t>(l)];
    lvl.level = l;
    lvl.intrinsics = cur_intrinsics;
    lvl.depth = cur_depth;
    lvl.vertices = computeVertexMap(lvl.depth, lvl.intrinsics);
    lvl.normals = computeNormalMap(lvl.vertices);

    if (l + 1 < config.num_levels) {
      cur_depth = downsampleDepthEdgeAware(lvl.depth, config.sigma_range);
      cur_intrinsics = cur_intrinsics.downsample();
    }
  }

  return pyramid;
}

PyramidLevelStats SurfaceMeasurement::computeLevelStats(const PyramidLevel& level) {
  PyramidLevelStats stats;
  stats.level = level.level;
  stats.width = level.depth.width;
  stats.height = level.depth.height;
  stats.total_pixels = level.depth.size();

  float min_d = std::numeric_limits<float>::max();
  float max_d = 0.0f;
  double sum_d = 0.0;

  float min_n = std::numeric_limits<float>::max();
  float max_n = 0.0f;

  for (std::size_t i = 0; i < stats.total_pixels; ++i) {
    const float d = level.depth.data[i];
    if (isValidDepth(d)) {
      ++stats.valid_depths;
      min_d = std::min(min_d, d);
      max_d = std::max(max_d, d);
      sum_d += static_cast<double>(d);
    }
    const Eigen::Vector3f& v = level.vertices.data[i];
    if (isValidVertex(v)) {
      ++stats.valid_vertices;
    }
    const Eigen::Vector3f& n = level.normals.data[i];
    if (isValidNormal(n)) {
      ++stats.valid_normals;
      const float norm = n.norm();
      min_n = std::min(min_n, norm);
      max_n = std::max(max_n, norm);
      if (isValidVertex(v) && n.dot(v) < 0.0f) {
        ++stats.camera_facing_normals;
      }
    }
  }

  if (stats.valid_depths > 0) {
    stats.min_depth_m = min_d;
    stats.max_depth_m = max_d;
    stats.mean_depth_m = sum_d / static_cast<double>(stats.valid_depths);
  }
  if (stats.valid_normals > 0) {
    stats.min_normal_norm = min_n;
    stats.max_normal_norm = max_n;
  }

  return stats;
}

}  // namespace kf
