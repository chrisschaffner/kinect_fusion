#pragma once

#include "kf/types.hpp"

#include <Eigen/Core>

#include <array>
#include <vector>

namespace kf {

/// Configuration parameters for KinectFusion Stage 2 (Pose Estimation).
struct IcpConfig {
  std::array<int, 3> iterations = {10, 5, 4};  ///< ICP iterations per pyramid level (0 = finest).
  float max_distance_m = 0.1f;                 ///< Correspondence distance threshold epsilon_d.
  float max_angle_deg = 20.0f;                 ///< Normal angle threshold epsilon_theta.
  float min_eigenvalue_ratio = 1e-6f;          ///< Reject if lambda_min / lambda_max of A^T A is lower.
  float max_translation_m = 0.2f;              ///< Reject if the pose moves further from the initial guess.
  float max_rotation_deg = 20.0f;              ///< Reject if the pose rotates further from the initial guess.
};

/// Model-predicted vertex and normal maps for one pyramid level, in world coordinates.
struct ModelLevel {
  VertexMap vertices;
  NormalMap normals;
};

/// Statistics of one Gauss-Newton iteration, measured before its update is applied.
struct IcpIterationStats {
  int level = 0;
  int iteration = 0;
  int inliers = 0;
  float rmse_m = 0.0f;              ///< Root mean point-to-plane residual of the inliers.
  float eigenvalue_ratio = 0.0f;    ///< lambda_min / lambda_max of A^T A.
};

/// Result of aligning one frame to the model.
struct IcpResult {
  Eigen::Matrix4f T_wc = Eigen::Matrix4f::Identity();  ///< Estimated camera pose T_g,k.
  bool valid = false;  ///< False if tracking failed; T_wc then equals the initial guess.
  std::vector<IcpIterationStats> stats;
};

/// KinectFusion Stage 2: coarse-to-fine projective point-to-plane ICP.
class PoseEstimation {
 public:
  /// Transforms a frame's camera-space pyramid maps to world coordinates with pose T_wc.
  /// Used as the model for frame-to-frame tracking until raycasting provides it.
  static std::vector<ModelLevel> toWorldModel(const SurfaceMeasurementPyramid& frame,
                                              const Eigen::Matrix4f& T_wc);

  /// Estimates the pose of frame by aligning it to the model seen from T_wc_model.
  static IcpResult estimatePose(const SurfaceMeasurementPyramid& frame,
                                const std::vector<ModelLevel>& model,
                                const Eigen::Matrix4f& T_wc_model,
                                const Eigen::Matrix4f& T_wc_init,
                                const IcpConfig& config = {});
};

}  // namespace kf
