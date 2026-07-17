/*
 * Copyright (c) 2024 - 2026 QDMI Maintainers
 * All rights reserved.
 *
 * Licensed under the Apache License v2.0 with LLVM Exceptions (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * https://llvm.org/LICENSE.txt
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS, WITHOUT
 * WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied. See the
 * License for the specific language governing permissions and limitations under
 * the License.
 *
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 */

/** @file
 * @brief Deliberately empty. The gpusim-qdmi-driver target's actual code is
 * QDMI's own examples/driver/qdmi_example_driver.cpp (the qdmi::example_driver
 * target), whole-archive-linked in by driver/CMakeLists.txt so its exported
 * QDMI client_interface symbols (QDMI_driver_init, QDMI_session_alloc,
 * QDMI_device_create_job, QDMI_job_submit, and so on) end up in a real
 * shared library instead of a static archive nothing outside this build can
 * dlopen. This file exists only because add_library(... SHARED) requires at
 * least one translation unit.
 */
