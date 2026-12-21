cmake_minimum_required(VERSION 3.16)
project(kinect_fusion VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

# Homebrew fallback hints on macOS
if(APPLE)
  list(APPEND CMAKE_PREFIX_PATH "/opt/homebrew" "/usr/local")
endif()

find_package(Eigen3 REQUIRED NO_MODULE)
find_package(FreeImage REQUIRED)

add_library(kinect_fusion_core
  src/tum_rgbd_loader.cpp
  src/surface_measurement.cpp
  src/visualization.cpp
  src/tsdf_volume.cpp
  src/pose_estimation.cpp
  src/marching_cubes.cpp
)

target_include_directories(kinect_fusion_core
  PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
)

target_link_libraries(kinect_fusion_core
  PUBLIC
    Eigen3::Eigen
    FreeImage::FreeImage
)

target_compile_options(kinect_fusion_core
  PRIVATE
    -Wall -Wextra -Wpedantic
)

add_executable(week1_check
  apps/week1_check.cpp
)
target_link_libraries(week1_check PRIVATE kinect_fusion_core)
target_compile_options(week1_check PRIVATE -Wall -Wextra -Wpedantic)

add_executable(week2_check
  apps/week2_check.cpp
)
target_link_libraries(week2_check PRIVATE kinect_fusion_core)
target_compile_options(week2_check PRIVATE -Wall -Wextra -Wpedantic)

enable_testing()
add_executable(test_week1
  tests/test_week1.cpp
)
target_link_libraries(test_week1 PRIVATE kinect_fusion_core)
target_compile_options(test_week1 PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(test_week1 PRIVATE KF_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME week1_unit_tests COMMAND test_week1)

add_executable(test_week2
  tests/test_week2.cpp
)
target_link_libraries(test_week2 PRIVATE kinect_fusion_core)
target_compile_options(test_week2 PRIVATE -Wall -Wextra -Wpedantic)
target_compile_definitions(test_week2 PRIVATE KF_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")

add_test(NAME week2_unit_tests COMMAND test_week2)
