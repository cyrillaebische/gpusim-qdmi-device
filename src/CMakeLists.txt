# Copyright (c) 2024 - 2026 QDMI Maintainers
# All rights reserved.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://llvm.org/LICENSE.txt
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
# WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
# License for the specific language governing permissions and limitations under
# the License.
#
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

include(GNUInstallDirs)

# Generate QDMI headers with the specified prefix
generate_prefixed_qdmi_headers(${QDMI_PREFIX})

# Collect source files
file(GLOB_RECURSE SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/*.cpp")
# simulator_cpu.cpp and simulator_gpu.cu both define run_circuit_and_sample();
# exactly one may be linked in, selected by GPUSIM_ENABLE_GPU_BACKEND (see
# cmake/GpuBackend.cmake). simulator_gpu.cu is never in SRC_FILES (the glob
# above only matches *.cpp) and is added explicitly below when enabled.
if(GPUSIM_ENABLE_GPU_BACKEND)
  list(REMOVE_ITEM SRC_FILES "${CMAKE_CURRENT_SOURCE_DIR}/simulator_cpu.cpp")
endif()
# cmake-format: off
# TODO: Uncomment the following line if you have private headers to include
# file(GLOB_RECURSE PRIVATE_HEADER_FILES "${PROJECT_SOURCE_DIR}/include/*.hpp")
# cmake-format: on
file(GLOB_RECURSE PUBLIC_HEADER_FILES "${CMAKE_CURRENT_BINARY_DIR}/include/*.h")

add_library(${QDMI_TARGET_NAME} SHARED)
target_compile_features(${QDMI_TARGET_NAME} PRIVATE cxx_std_20)
get_target_property(qdmi_library_VERSION qdmi::qdmi VERSION)
target_compile_definitions(
  ${QDMI_TARGET_NAME}
  PRIVATE QDMI_VERSION="${qdmi_library_VERSION}"
          ${QDMI_PREFIX}_QDMI_DEVICE_VERSION="${PROJECT_VERSION}"
          ${QDMI_PREFIX}_QDMI_device_EXPORTS)
set_target_properties(
  ${QDMI_TARGET_NAME}
  PROPERTIES C_VISIBILITY_PRESET hidden
             CXX_VISIBILITY_PRESET hidden
             VISIBILITY_INLINES_HIDDEN 1)
target_sources(${QDMI_TARGET_NAME} PRIVATE ${SRC_FILES})

target_sources(
  ${QDMI_TARGET_NAME}
  # cmake-format: off
  # TODO: Uncomment the following block if you have private headers to include
  #    PRIVATE FILE_SET
  #    private_headers
  #    TYPE
  #    HEADERS
  #    BASE_DIRS
  #    ${PROJECT_SOURCE_DIR}/include
  #    FILES
  #    ${PRIVATE_HEADER_FILES}
  # cmake-format: on
  PUBLIC FILE_SET
         public_headers
         TYPE
         HEADERS
         BASE_DIRS
         ${CMAKE_CURRENT_BINARY_DIR}/include
         FILES
         ${PUBLIC_HEADER_FILES})

target_link_libraries(${QDMI_TARGET_NAME} PRIVATE qdmi::qdmi_project_warnings)

if(GPUSIM_ENABLE_GPU_BACKEND)
  # Kept as its own OBJECT library, deliberately not linked against
  # qdmi::qdmi_project_warnings: those are GCC/Clang-specific flags (e.g.
  # -Wduplicated-cond, -Wlogical-op) that nvcc is not guaranteed to accept,
  # and there's no clean way to exclude a single translation unit's flags
  # once qdmi_project_warnings is linked onto the main target.
  # No CUDA_SEPARABLE_COMPILATION: there's a single .cu file with no custom
  # __device__/__global__ kernels (cuStateVec is called host-side only), so
  # relocatable device code / a device-link step is not needed here.
  add_library(gpusim_simulator_gpu OBJECT simulator_gpu.cu)
  set_target_properties(gpusim_simulator_gpu PROPERTIES POSITION_INDEPENDENT_CODE ON)
  target_include_directories(gpusim_simulator_gpu PUBLIC ${CUSTATEVEC_INCLUDE_DIR})
  target_link_libraries(gpusim_simulator_gpu PUBLIC ${CUSTATEVEC_LIBRARY} CUDA::cudart)

  target_link_libraries(${QDMI_TARGET_NAME} PRIVATE gpusim_simulator_gpu)
  target_compile_definitions(${QDMI_TARGET_NAME} PRIVATE GPUSIM_GPU_BACKEND)
endif()

option(ENABLE_COVERAGE "Enable coverage reporting" OFF)
if(ENABLE_COVERAGE)
  target_link_libraries(${QDMI_TARGET_NAME} PRIVATE qdmi::qdmi_coverage_flags)
endif()

set(${QDMI_PREFIX}_QDMI_CONFIG_INSTALL_DIR
    "${CMAKE_INSTALL_DATADIR}/cmake/${QDMI_TARGET_NAME}"
    CACHE INTERNAL "Config install directory")

include(CMakePackageConfigHelpers)
configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/${QDMI_TARGET_NAME}-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/${QDMI_TARGET_NAME}-config.cmake"
  INSTALL_DESTINATION ${${QDMI_PREFIX}_QDMI_CONFIG_INSTALL_DIR}
  NO_SET_AND_CHECK_MACRO NO_CHECK_REQUIRED_COMPONENTS_MACRO)
write_basic_package_version_file(
  "${QDMI_TARGET_NAME}-config-version.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMinorVersion)

if(INSTALL_GPUSIM_QDMI_DEVICE)
  install(
    FILES "${CMAKE_CURRENT_BINARY_DIR}/${QDMI_TARGET_NAME}-config.cmake"
          "${CMAKE_CURRENT_BINARY_DIR}/${QDMI_TARGET_NAME}-config-version.cmake"
    DESTINATION ${${QDMI_PREFIX}_QDMI_CONFIG_INSTALL_DIR}
    COMPONENT ${QDMI_TARGET_NAME}_Development)

  # cmake-format: off
  install(
    TARGETS ${QDMI_TARGET_NAME}
    EXPORT ${QDMI_TARGET_NAME}-targets
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
            COMPONENT ${QDMI_TARGET_NAME}_Runtime
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ${QDMI_TARGET_NAME}_Runtime
            NAMELINK_COMPONENT ${QDMI_TARGET_NAME}_Development
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
            COMPONENT ${QDMI_TARGET_NAME}_Development
    FILE_SET public_headers
            DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
            COMPONENT ${QDMI_TARGET_NAME}_Development)
  # cmake-format: on

  install(
    EXPORT ${QDMI_TARGET_NAME}-targets
    FILE ${QDMI_TARGET_NAME}-targets.cmake
    DESTINATION ${${QDMI_PREFIX}_QDMI_CONFIG_INSTALL_DIR}
    COMPONENT ${QDMI_TARGET_NAME}_Development)
endif()
