#pragma once

#include "kf/tsdf_volume.hpp"

#include <Eigen/Core>

#include <string>
#include <vector>

namespace kf {

/// Indexed triangle mesh in world coordinates.
struct TriangleMesh {
  std::vector<Eigen::Vector3f> vertices;
  std::vector<Eigen::Vector3i> faces;
};

/// Marching Cubes mesh extraction from a TSDF volume (tables from the exercise template).
class MarchingCubes {
 public:
  /// Extracts the F = 0 isosurface, using only cells whose 8 corners have been observed.
  static TriangleMesh extract(const TsdfVolume& volume);

  /// Writes a mesh as binary little-endian PLY (viewable in MeshLab).
  static void writePly(const TriangleMesh& mesh, const std::string& path);
};

}  // namespace kf
