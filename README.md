# Real-Time KinectFusion in C++ and CUDA

Technical University of Munich — **3D Scanning & Motion Capture** (Winter Term 2026/27)

A faithful C++17 / CUDA re-implementation of **KinectFusion** (Newcombe et al., ISMAR 2011) that reconstructs a dense 3D surface from a moving depth camera in real time while tracking its 6-DoF pose against the globally fused Truncated Signed Distance Function (TSDF) volume.

## Team Members & Stage Ownership

Each member owns one pipeline stage end-to-end (CPU reference, CUDA port, and verification checks) and reviews the others' code:

| Member | Primary Ownership |
| :--- | :--- |
| **Christopher Schaffner** | Surface measurement (bilateral filter, vertex/normal pyramids) |
| **Jonathan Stern** | Pose estimation (projective point-to-plane ICP) |
| **Yangcheng Liu** | Volumetric integration (TSDF fusion) & Marching Cubes meshing |
| **Gustavo Willner Grain Rodrigues** | Raycasting (surface prediction) & TUM RGB-D evaluation |

---

## Pipeline Overview

Each incoming depth map $R_k$ passes through four data-parallel stages:

1. **Surface measurement**: Bilateral filtering denoises $R_k$ while preserving depth edges ($D_k$). Back-projection with intrinsics $K$ produces a vertex map $V_k$, and finite-difference cross products produce normals $N_k$. A 3-level pyramid ($640\times480$, $320\times240$, $160\times120$) is built via edge-aware $2\times2$ block averaging.
2. **Pose estimation**: Camera pose $T_{g,k}$ aligns $V_k$ to the model-predicted maps $\hat{V}_{k-1}, \hat{N}_{k-1}$ via projective data association and coarse-to-fine (4/5/10 iterations) point-to-plane ICP solved by Cholesky decomposition.
3. **Volumetric integration**: Voxels storing TSDF value $F$ and weight $W$ are projected into the raw depth map and updated with a weighted running average.
4. **Surface prediction**: Raycasting the TSDF from the current pose locates the zero crossing (refined by trilinear interpolation) and computes normals from the TSDF gradient for the next frame and shaded visualization. Meshes are extracted with Marching Cubes.

---

## Weekly Milestones & Verification Checks

| Status | Week | Tasks | Check (output $\rightarrow$ pass criterion) |
| :---: | :--- | :--- | :--- |
| Done | **7–13 Dec** | Set up project and TUM RGB-D loader. Bilateral filtering, Construct vertex, normal pyramids. | Load `fr1/xyz`, verify the depth scale, and inspect vertex and normal maps at each pyramid level. |
| Done | **14–20 Dec** | TSDF integration with ground-truth poses; projective point-to-plane ICP | Recover the expected TSDF zero crossing on a synthetic plane and verify that ICP recovers a known rigid transform. |
| Planned | **21 Dec–10 Jan\*** | Raycasting; full frame-to-model loop; mesh export | Raycast depth at a GT pose matches the measured depth (median error $<3\text{ cm}$); frame-to-frame relative poses within $\sim 5\text{ cm} / 3^\circ$ of ground truth |
| Planned | **11–17 Jan** | Profile the CPU pipeline. Port TSDF integration and raycasting to CUDA. | Every kernel matches the CPU output (max. difference $<10^{-4}$), identical poses; per-stage timings logged |
| Planned | **18–24 Jan** | Coarse-to-fine tuning, stability check; evaluation scripts; optional extensions | ATE with the official TUM script on three sequences; frame-to-model beats frame-to-frame; $\ge 30\text{ fps}$ at $256^3$ |
| Planned | **25–31 Jan** | Experiments, ablations; buffer | Runtime vs. resolution and bilateral on/off results complete |
| Planned | **1–8 Feb** | Final report and video | Submitted |

\* *Spans the holidays.*

### Optional Extensions (Time Permitting)

1. **Uncertainty-aware integration**: Replace constant fusion weight $w$ with per-pixel confidence $w(\mathbf{u}) = 1 / (\sigma^2(\mathbf{u}) + \epsilon)$ from depth gradients or noise estimates.
2. **Temporal consistency**: Down-weight observations that disagree with the model-predicted depth.
3. **Dynamic-scene handling**: Exclude regions flagged by temporal inconsistency from fusion to reduce ghosting.
4. **Adaptive, multi-resolution TSDF**: Allocate finer voxels in regions with detailed geometry.

---

## Requirements & Datasets

- **Dependencies**: C++17 compiler, CMake ($\ge 3.16$), Eigen, FreeImage, CUDA (for later GPU stages), MeshLab (for viewing exported meshes).
- **Datasets**: [TUM RGB-D](https://cvg.cit.tum.de/data/datasets/rgbd-dataset) ($640\times480$ calibrated depth with `depth_scale = 5000` raw units/meter and ground-truth trajectories):
  - `rgbd_dataset_freiburg1_xyz` (`fr1/xyz`) — development & Week 1–3 verification
  - `rgbd_dataset_freiburg1_desk` (`fr1/desk`) — evaluation
  - `rgbd_dataset_freiburg3_long_office_household` (`fr3/long_office_household`) — evaluation

On macOS with Homebrew:

```bash
brew install cmake eigen freeimage
```

---

## Repository Structure

```text
.
├── CMakeLists.txt
├── cmake/
│   └── FindFreeImage.cmake
├── include/kf/
│   ├── types.hpp                # CameraIntrinsics, Image2D, PyramidLevel, validity helpers
│   ├── tum_rgbd_loader.hpp      # TUM RGB-D index parser, FreeImage 16-bit PNG & RGB loader
│   ├── surface_measurement.hpp  # Bilateral filter, 3-level pyramid, vertex & normal maps
│   ├── pose_estimation.hpp      # Coarse-to-fine projective point-to-plane ICP
│   ├── tsdf_volume.hpp          # TSDF voxel grid and volumetric integration
│   ├── marching_cubes.hpp       # Mesh extraction from the TSDF, PLY export
│   └── visualization.hpp        # FreeImage PNG colorization helpers for depth/vertices/normals
├── src/
│   ├── freeimage_guard.hpp
│   ├── tum_rgbd_loader.cpp
│   ├── surface_measurement.cpp
│   ├── pose_estimation.cpp
│   ├── tsdf_volume.cpp
│   ├── marching_cubes.cpp
│   └── visualization.cpp
├── apps/
│   ├── week1_check.cpp          # CLI to inspect fr1/xyz depth scale & 3-level pyramid outputs
│   └── week2_check.cpp          # CLI for GT-pose TSDF fusion + mesh, and frame-to-frame ICP
├── scripts/
│   └── plot_week2.py            # Week 2 report figures (ICP energy, trajectory)
└── tests/
    ├── test_week1.cpp           # Unit & dataset tests (run via ctest)
    └── test_week2.cpp           # TSDF integration and ICP tests
```

---

## Build & Run (Week 1)

### 1. Download `fr1/xyz` (if not already in `data/`)

```bash
mkdir -p data
curl -fL -o data/rgbd_dataset_freiburg1_xyz.tgz \
  https://cvg.cit.tum.de/rgbd/dataset/freiburg1/rgbd_dataset_freiburg1_xyz.tgz
tar -xzf data/rgbd_dataset_freiburg1_xyz.tgz -C data
rm data/rgbd_dataset_freiburg1_xyz.tgz
```

### 2. Configure, Build, and Test

```bash
cmake -S . -B build
cmake --build build -j4
ctest --test-dir build --output-on-failure
```

### 3. Run Week 1 Verification & Export Visuals

```bash
./build/week1_check --dataset data/rgbd_dataset_freiburg1_xyz --frame 0 --out output/week1
```

Options:
- `--dataset <dir>`: Path to a TUM RGB-D sequence (intrinsics auto-inferred for `fr1`/`fr2`/`fr3`).
- `--frame <idx>`: Depth frame index to inspect (default `0`).
- `--out <dir>`: Output directory for inspection PNGs (`raw_depth.png`, `rgb.png`, and per-level `level{0,1,2}_{depth,vertices,normals}.png`).
- `--no-bilateral`: Disable bilateral filtering to compare against unfiltered inputs.

## Run Week 2 (TSDF Integration & ICP)

```bash
./build/week2_check --dataset data/rgbd_dataset_freiburg1_xyz --frames 200 --out output/week2
python scripts/plot_week2.py output/week2
```

`week2_check` fuses the frames into the TSDF with ground-truth poses and exports `mesh_gt_poses.ply`. It also tracks the same frames with frame-to-frame ICP and writes `trajectory_icp.txt` and `trajectory_gt.txt` (TUM format) plus per-iteration `icp_stats.csv`. Options: `--resolution <n>` (default `256`) and `--size <m>` (default `2.5`) set the volume. The plot script turns the outputs into `icp_energy.png` and `trajectory.png` (needs `matplotlib`).
