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
 * @brief The seam between QDMI plumbing (gpusim_device.cpp) and the
 * simulation engine. Exactly one of simulator_cpu.cpp / simulator_gpu.cu is
 * compiled in, selected by the GPUSIM_ENABLE_GPU_BACKEND CMake option; both
 * implement this same interface, so nothing above this seam needs to know
 * which engine is active.
 */

#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "qasm_parser.h"

/// The device's fixed qubit capacity. Circuits are free to use any subset
/// of these qubits with any supported gate sequence; the capacity itself
/// (like a real QPU's fixed physical qubit count) does not vary per job.
constexpr size_t NUM_QUBITS = 4;

/// Simulates `circuit` and returns `num_shots` sampled bitstrings, one per
/// shot. Each bitstring has qubit 0 as its rightmost character (see
/// callers for why this convention matters).
std::vector<std::string> run_circuit_and_sample(const ParsedCircuit &circuit, size_t num_shots);
