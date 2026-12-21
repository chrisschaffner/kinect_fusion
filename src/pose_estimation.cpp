#include "kf/pose_estimation.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/LU>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace kf {

namespace {

using Matrix6d = Eigen::Matrix<double, 6, 6>;
using Vector6d = Eigen::Matrix<double, 6, 1>;

constexpr float kDegToRad = 3.14159265358979f / 180.0f;

}  // namespace

std::vector<ModelLevel> PoseEstimation::toWorldModel(const SurfaceMeasurementPyramid& frame,
                                                     const Eigen::Matrix4f& T_wc) {
  const Eigen::Matrix3f R = T_wc.topLeftCorner<3, 3>();
  const Eigen::Vector3f t = T_wc.topRightCorner<3, 1>();

  std::vector<ModelLevel> model(frame.levels.size());
  for (std::size_t l = 0; l < frame.levels.size(); ++l) {
    const PyramidLevel& lvl = frame.levels[l];
    ModelLevel& m = model[l];
    m.vertices = VertexMap(lvl.vertices.width, lvl.vertices.height, Eigen::Vector3f::Zero());
    m.normals = NormalMap(lvl.normals.width, lvl.normals.height, Eigen::Vector3f::Zero());
    for (std::size_t i = 0; i < lvl.vertices.size(); ++i) {
      // Invalid entries stay zero; a valid normal implies a valid vertex.
      if (isValidVertex(lvl.vertices.data[i])) {
        m.vertices.data[i] = R * lvl.vertices.data[i] + t;
      }
      if (isValidNormal(lvl.normals.data[i])) {
        m.normals.data[i] = R * lvl.normals.data[i];
      }
    }
  }
  return model;
}

IcpResult PoseEstimation::estimatePose(const SurfaceMeasurementPyramid& frame,
                                       const std::vector<ModelLevel>& model,
                                       const Eigen::Matrix4f& T_wc_model,
                                       const Eigen::Matrix4f& T_wc_init,
                                       const IcpConfig& config) {
  const int num_levels = static_cast<int>(
      std::min({frame.levels.size(), model.size(), config.iterations.size()}));
  if (num_levels == 0) {
    throw std::invalid_argument("PoseEstimation needs at least one pyramid level");
  }

  const Eigen::Matrix4f T_cw_model = T_wc_model.inverse();
  const Eigen::Matrix3f R_model = T_cw_model.topLeftCorner<3, 3>();
  const Eigen::Vector3f t_model = T_cw_model.topRightCorner<3, 1>();
  const float min_cos = std::cos(config.max_angle_deg * kDegToRad);

  IcpResult result;
  result.T_wc = T_wc_init;
  Eigen::Matrix3f R = T_wc_init.topLeftCorner<3, 3>();
  Eigen::Vector3f t = T_wc_init.topRightCorner<3, 1>();

  for (int l = num_levels - 1; l >= 0; --l) {
    const PyramidLevel& lvl = frame.levels[static_cast<std::size_t>(l)];
    const ModelLevel& m = model[static_cast<std::size_t>(l)];
    const CameraIntrinsics& K = lvl.intrinsics;

    for (int it = 0; it < config.iterations[static_cast<std::size_t>(l)]; ++it) {
      Matrix6d ATA = Matrix6d::Zero();
      Vector6d ATb = Vector6d::Zero();
      double sq_error = 0.0;
      int inliers = 0;

      for (int v = 0; v < lvl.vertices.height; ++v) {
        for (int u = 0; u < lvl.vertices.width; ++u) {
          const Eigen::Vector3f& n_k = lvl.normals.at(u, v);
          if (!isValidNormal(n_k)) {
            continue;
          }
          const Eigen::Vector3f v_g = R * lvl.vertices.at(u, v) + t;

          // Projective data association: look up the model pixel this vertex projects to.
          const Eigen::Vector3f p = R_model * v_g + t_model;
          if (p.z() <= 0.0f) {
            continue;
          }
          const int pu = static_cast<int>(std::lround(K.fx * p.x() / p.z() + K.cx));
          const int pv = static_cast<int>(std::lround(K.fy * p.y() / p.z() + K.cy));
          if (!m.normals.inBounds(pu, pv)) {
            continue;
          }
          const Eigen::Vector3f& n_m = m.normals.at(pu, pv);
          if (!isValidNormal(n_m)) {
            continue;
          }
          const Eigen::Vector3f& v_m = m.vertices.at(pu, pv);
          if ((v_g - v_m).norm() > config.max_distance_m || (R * n_k).dot(n_m) < min_cos) {
            continue;
          }

          // Linearized point-to-plane residual r + [v_g x n_m; n_m]^T x, x = (omega, t_inc).
          Vector6d a;
          a.head<3>() = v_g.cross(n_m).cast<double>();
          a.tail<3>() = n_m.cast<double>();
          const double r = static_cast<double>(n_m.dot(v_g - v_m));
          ATA.noalias() += a * a.transpose();
          ATb.noalias() -= a * r;
          sq_error += r * r;
          ++inliers;
        }
      }

      IcpIterationStats s;
      s.level = l;
      s.iteration = it;
      s.inliers = inliers;
      if (inliers > 0) {
        s.rmse_m = static_cast<float>(std::sqrt(sq_error / inliers));
      }
      const Vector6d eigenvalues = Eigen::SelfAdjointEigenSolver<Matrix6d>(ATA).eigenvalues();
      if (eigenvalues(5) > 0.0) {
        s.eigenvalue_ratio = static_cast<float>(eigenvalues(0) / eigenvalues(5));
      }
      result.stats.push_back(s);

      if (inliers < 6 || s.eigenvalue_ratio < config.min_eigenvalue_ratio) {
        return result;  // Ill-conditioned: keep the initial guess and report failure.
      }

      const Vector6d x = ATA.ldlt().solve(ATb);
      const Eigen::Vector3f omega = x.head<3>().cast<float>();
      const float angle = omega.norm();
      const Eigen::Matrix3f R_inc =
          angle > 0.0f ? Eigen::AngleAxisf(angle, omega / angle).toRotationMatrix()
                       : Eigen::Matrix3f::Identity();
      R = R_inc * R;
      t = R_inc * t + x.tail<3>().cast<float>();
    }
  }

  // Reject implausibly large jumps away from the initial guess.
  const Eigen::Matrix3f R_delta = T_wc_init.topLeftCorner<3, 3>().transpose() * R;
  const float delta_t = (t - T_wc_init.topRightCorner<3, 1>()).norm();
  const float delta_r = Eigen::AngleAxisf(R_delta).angle();
  if (delta_t > config.max_translation_m || delta_r > config.max_rotation_deg * kDegToRad) {
    return result;
  }

  result.T_wc.topLeftCorner<3, 3>() = R;
  result.T_wc.topRightCorner<3, 1>() = t;
  result.valid = true;
  return result;
}

}  // namespace kf
