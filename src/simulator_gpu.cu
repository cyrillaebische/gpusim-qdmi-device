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
 * @brief GPU statevector engine (NVIDIA cuStateVec): applies a
 * ParsedCircuit's gates to a device-resident statevector via
 * custatevecApplyMatrix and samples shots via the cuStateVec Sampler API.
 * Selected by CMake when GPUSIM_ENABLE_GPU_BACKEND is ON.
 */

#include "simulator.h"

#include <cuComplex.h>
#include <custatevec.h>

#include <array>
#include <cmath>
#include <random>
#include <sstream>
#include <stdexcept>

namespace {

void check_cuda(cudaError_t err, const char *what) {
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string(what) + " failed: " + cudaGetErrorString(err));
  }
}

void check_csv(custatevecStatus_t status, const char *what) {
  if (status != CUSTATEVEC_STATUS_SUCCESS) {
    std::ostringstream oss;
    oss << what << " failed with cuStateVec status " << static_cast<int>(status);
    throw std::runtime_error(oss.str());
  }
}

// RAII guards so a thrown error mid-circuit doesn't leak GPU resources.
struct CudaBuffer {
  void *ptr = nullptr;
  explicit CudaBuffer(size_t bytes) {
    if (bytes > 0) {
      check_cuda(cudaMalloc(&ptr, bytes), "cudaMalloc");
    }
  }
  ~CudaBuffer() {
    if (ptr != nullptr) {
      cudaFree(ptr);
    }
  }
  CudaBuffer(const CudaBuffer &) = delete;
  CudaBuffer &operator=(const CudaBuffer &) = delete;
};

struct HandleGuard {
  custatevecHandle_t handle{};
  HandleGuard() { check_csv(custatevecCreate(&handle), "custatevecCreate"); }
  ~HandleGuard() { custatevecDestroy(handle); }
  HandleGuard(const HandleGuard &) = delete;
  HandleGuard &operator=(const HandleGuard &) = delete;
};

struct SamplerGuard {
  custatevecSamplerDescriptor_t sampler{};
  ~SamplerGuard() {
    if (sampler != nullptr) {
      custatevecSamplerDestroy(sampler);
    }
  }
};

using Matrix2x2 = std::array<cuDoubleComplex, 4>; // row-major: [m00, m01, m10, m11]

Matrix2x2 pauli_x_matrix() {
  return {make_cuDoubleComplex(0, 0), make_cuDoubleComplex(1, 0), make_cuDoubleComplex(1, 0),
          make_cuDoubleComplex(0, 0)};
}
Matrix2x2 pauli_y_matrix() {
  return {make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, -1), make_cuDoubleComplex(0, 1),
          make_cuDoubleComplex(0, 0)};
}
Matrix2x2 pauli_z_matrix() {
  return {make_cuDoubleComplex(1, 0), make_cuDoubleComplex(0, 0), make_cuDoubleComplex(0, 0),
          make_cuDoubleComplex(-1, 0)};
}
Matrix2x2 hadamard_matrix() {
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  return {make_cuDoubleComplex(kInvSqrt2, 0), make_cuDoubleComplex(kInvSqrt2, 0),
          make_cuDoubleComplex(kInvSqrt2, 0), make_cuDoubleComplex(-kInvSqrt2, 0)};
}
Matrix2x2 rx_matrix(double theta) {
  const double c = std::cos(theta / 2.0);
  const double s = std::sin(theta / 2.0);
  return {make_cuDoubleComplex(c, 0), make_cuDoubleComplex(0, -s), make_cuDoubleComplex(0, -s),
          make_cuDoubleComplex(c, 0)};
}
Matrix2x2 ry_matrix(double theta) {
  const double c = std::cos(theta / 2.0);
  const double s = std::sin(theta / 2.0);
  return {make_cuDoubleComplex(c, 0), make_cuDoubleComplex(-s, 0), make_cuDoubleComplex(s, 0),
          make_cuDoubleComplex(c, 0)};
}
Matrix2x2 rz_matrix(double theta) {
  return {make_cuDoubleComplex(std::cos(-theta / 2.0), std::sin(-theta / 2.0)), make_cuDoubleComplex(0, 0),
          make_cuDoubleComplex(0, 0), make_cuDoubleComplex(std::cos(theta / 2.0), std::sin(theta / 2.0))};
}

Matrix2x2 single_qubit_matrix(const std::string &name, const std::vector<double> &params) {
  if (name == "x") {
    return pauli_x_matrix();
  }
  if (name == "y") {
    return pauli_y_matrix();
  }
  if (name == "z") {
    return pauli_z_matrix();
  }
  if (name == "h") {
    return hadamard_matrix();
  }
  if (name == "rx") {
    return rx_matrix(params[0]);
  }
  if (name == "ry") {
    return ry_matrix(params[0]);
  }
  if (name == "rz") {
    return rz_matrix(params[0]);
  }
  throw std::logic_error("simulator_gpu: no matrix defined for gate '" + name + "'");
}

// Applies a (possibly controlled) single-qubit matrix to the GPU-resident
// statevector, querying and allocating whatever extra workspace cuStateVec
// requires for this particular gate.
void apply_matrix(custatevecHandle_t handle, void *d_sv, const Matrix2x2 &matrix,
                   const std::vector<int32_t> &targets, const std::vector<int32_t> &controls) {
  size_t workspace_size = 0;
  check_csv(custatevecApplyMatrixGetWorkspaceSize(
                handle, CUDA_C_64F, NUM_QUBITS, matrix.data(), CUDA_C_64F,
                CUSTATEVEC_MATRIX_LAYOUT_ROW, /*adjoint=*/0, static_cast<uint32_t>(targets.size()),
                static_cast<uint32_t>(controls.size()), CUSTATEVEC_COMPUTE_64F, &workspace_size),
            "custatevecApplyMatrixGetWorkspaceSize");

  const CudaBuffer workspace(workspace_size);
  check_csv(custatevecApplyMatrix(handle, d_sv, CUDA_C_64F, NUM_QUBITS, matrix.data(), CUDA_C_64F,
                                   CUSTATEVEC_MATRIX_LAYOUT_ROW, /*adjoint=*/0, targets.data(),
                                   static_cast<uint32_t>(targets.size()),
                                   controls.empty() ? nullptr : controls.data(), nullptr,
                                   static_cast<uint32_t>(controls.size()), CUSTATEVEC_COMPUTE_64F,
                                   workspace.ptr, workspace_size),
            "custatevecApplyMatrix");
}

} // namespace

std::vector<std::string> run_circuit_and_sample(const ParsedCircuit &circuit, size_t num_shots) {
  const size_t sv_size = 1ULL << NUM_QUBITS;
  CudaBuffer d_sv(sv_size * sizeof(cuDoubleComplex));
  check_cuda(cudaMemset(d_sv.ptr, 0, sv_size * sizeof(cuDoubleComplex)), "cudaMemset");
  const cuDoubleComplex one = make_cuDoubleComplex(1.0, 0.0);
  check_cuda(cudaMemcpy(d_sv.ptr, &one, sizeof(cuDoubleComplex), cudaMemcpyHostToDevice), "cudaMemcpy");

  HandleGuard guard;

  for (const auto &op : circuit.gates) {
    if (op.name == "cx") {
      apply_matrix(guard.handle, d_sv.ptr, pauli_x_matrix(), {static_cast<int32_t>(op.qubits[1])},
                   {static_cast<int32_t>(op.qubits[0])});
    } else if (op.name == "cz") {
      apply_matrix(guard.handle, d_sv.ptr, pauli_z_matrix(), {static_cast<int32_t>(op.qubits[1])},
                   {static_cast<int32_t>(op.qubits[0])});
    } else {
      apply_matrix(guard.handle, d_sv.ptr, single_qubit_matrix(op.name, op.params),
                   {static_cast<int32_t>(op.qubits[0])}, {});
    }
  }

  SamplerGuard sampler_guard;
  size_t sampler_workspace_size = 0;
  check_csv(custatevecSamplerCreate(guard.handle, d_sv.ptr, CUDA_C_64F, NUM_QUBITS, &sampler_guard.sampler,
                                     static_cast<uint32_t>(num_shots), &sampler_workspace_size),
            "custatevecSamplerCreate");
  const CudaBuffer sampler_workspace(sampler_workspace_size);
  check_csv(custatevecSamplerPreprocess(guard.handle, sampler_guard.sampler, sampler_workspace.ptr,
                                         sampler_workspace_size),
            "custatevecSamplerPreprocess");

  std::mt19937_64 rng{std::random_device{}()};
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  std::vector<double> randnums(num_shots);
  for (auto &r : randnums) {
    r = uniform(rng);
  }

  std::vector<custatevecIndex_t> bit_strings(num_shots);
  std::array<int32_t, NUM_QUBITS> bit_ordering{};
  for (size_t q = 0; q < NUM_QUBITS; ++q) {
    bit_ordering[q] = static_cast<int32_t>(q);
  }
  check_csv(custatevecSamplerSample(guard.handle, sampler_guard.sampler, bit_strings.data(),
                                     bit_ordering.data(), NUM_QUBITS, randnums.data(),
                                     static_cast<uint32_t>(num_shots), CUSTATEVEC_SAMPLER_OUTPUT_RANDNUM_ORDER),
            "custatevecSamplerSample");

  std::vector<std::string> results;
  results.reserve(num_shots);
  for (const auto outcome : bit_strings) {
    std::string bits(NUM_QUBITS, '0');
    for (size_t q = 0; q < NUM_QUBITS; ++q) {
      if ((outcome & (1LL << q)) != 0) {
        bits[NUM_QUBITS - 1 - q] = '1';
      }
    }
    results.push_back(std::move(bits));
  }
  return results;
}
