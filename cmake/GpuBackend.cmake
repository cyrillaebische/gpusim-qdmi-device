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

option(
  GPUSIM_ENABLE_GPU_BACKEND
  "Build the GPU-accelerated (cuStateVec) simulator backend instead of the CPU reference engine"
  OFF)

if(GPUSIM_ENABLE_GPU_BACKEND)
  enable_language(CUDA)
  if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES native)
  endif()
  find_package(CUDAToolkit REQUIRED)

  set(CUSTATEVEC_ROOT
      ""
      CACHE
        PATH
        "Root of a cuQuantum/cuStateVec install (containing include/custatevec.h and lib/libcustatevec.so) -- e.g. a pip-installed 'cuquantum' package's directory"
  )

  find_path(CUSTATEVEC_INCLUDE_DIR custatevec.h HINTS ${CUSTATEVEC_ROOT}/include
                                                       $ENV{CUSTATEVEC_ROOT}/include)
  find_library(CUSTATEVEC_LIBRARY custatevec HINTS ${CUSTATEVEC_ROOT}/lib
                                                    $ENV{CUSTATEVEC_ROOT}/lib)

  if(NOT CUSTATEVEC_INCLUDE_DIR OR NOT CUSTATEVEC_LIBRARY)
    message(
      FATAL_ERROR
        "[gpusim][gpu] cuStateVec not found. Set -DCUSTATEVEC_ROOT=<path> to a "
        "cuQuantum/cuStateVec install (e.g. a pip-installed 'cuquantum' "
        "package's directory, containing include/custatevec.h and "
        "lib/libcustatevec.so).")
  endif()

  message(STATUS "[gpusim][gpu] Using cuStateVec headers: ${CUSTATEVEC_INCLUDE_DIR}")
  message(STATUS "[gpusim][gpu] Using cuStateVec library: ${CUSTATEVEC_LIBRARY}")
endif()
