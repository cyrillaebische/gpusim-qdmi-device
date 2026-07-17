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

set(GPUSIM_GPU_DEVICE_LIB
    "${CMAKE_SOURCE_DIR}/build-gpu/src/libgpusim-qdmi-device.so"
    CACHE
      FILEPATH
      "Path to a separately-built GPU-backend libgpusim-qdmi-device.so (from a GPUSIM_ENABLE_GPU_BACKEND=ON build), listed in the generated qdmi.conf"
)

# qdmi::example_driver (QDMI/examples/driver/qdmi_example_driver.cpp) is a
# static library; nothing outside this build can dlopen it directly, and
# nothing in driver_shim.cpp calls into it either, so a plain
# target_link_libraries would pull in none of its object code. WHOLE_ARCHIVE
# forces all of it in regardless, so its QDMI_driver_init/QDMI_session_*/
# QDMI_device_*/QDMI_job_* symbols end up exported from this real .so.
add_library(gpusim-qdmi-driver SHARED driver_shim.cpp)
target_link_libraries(gpusim-qdmi-driver PRIVATE $<LINK_LIBRARY:WHOLE_ARCHIVE,qdmi::example_driver>)

# gpusim-qdmi-device is this same build tree's own device target -- always
# the CPU engine here, since GPUSIM_BUILD_DRIVER and GPUSIM_ENABLE_GPU_BACKEND
# must not both be set for the same tree (see the project README / build
# instructions): otherwise this entry and GPUSIM_GPU_DEVICE_LIB would both
# point at GPU-backed libraries, registering the GPU device twice instead of
# one CPU + one GPU device.
set(_qdmi_conf_content "$<TARGET_FILE:gpusim-qdmi-device> GPUSIM\n")
if(EXISTS "${GPUSIM_GPU_DEVICE_LIB}")
  string(APPEND _qdmi_conf_content "${GPUSIM_GPU_DEVICE_LIB} GPUSIM\n")
else()
  message(
    WARNING
      "[gpusim][driver] GPUSIM_GPU_DEVICE_LIB not found (${GPUSIM_GPU_DEVICE_LIB}) -- "
      "generated qdmi.conf will only list the CPU device. Build build-gpu/ first, "
      "or pass -DGPUSIM_GPU_DEVICE_LIB=<path>, then reconfigure.")
endif()
file(GENERATE OUTPUT "$<TARGET_FILE_DIR:gpusim-qdmi-driver>/qdmi.conf" CONTENT "${_qdmi_conf_content}")
