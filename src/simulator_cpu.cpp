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
 * @brief CPU statevector engine: applies a ParsedCircuit's gates to a
 * dense statevector and samples shots from the resulting distribution.
 * Selected by CMake when GPUSIM_ENABLE_GPU_BACKEND is OFF (the default).
 */

#include "simulator.h"

#include <array>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>

namespace {

using Complex = std::complex<double>;
using Matrix2x2 = std::array<Complex, 4>; // row-major: [m00, m01, m10, m11]

void apply_1q_matrix(std::vector<Complex> &sv, size_t target, const Matrix2x2 &m) {
  const size_t stride = 1ULL << target;
  for (size_t i = 0; i < sv.size(); ++i) {
    if ((i & stride) == 0) {
      const size_t j = i | stride;
      const Complex a = sv[i];
      const Complex b = sv[j];
      sv[i] = m[0] * a + m[1] * b;
      sv[j] = m[2] * a + m[3] * b;
    }
  }
}

void apply_controlled_1q_matrix(std::vector<Complex> &sv, size_t control, size_t target,
                                 const Matrix2x2 &m) {
  const size_t cstride = 1ULL << control;
  const size_t tstride = 1ULL << target;
  for (size_t i = 0; i < sv.size(); ++i) {
    if ((i & cstride) != 0 && (i & tstride) == 0) {
      const size_t j = i | tstride;
      const Complex a = sv[i];
      const Complex b = sv[j];
      sv[i] = m[0] * a + m[1] * b;
      sv[j] = m[2] * a + m[3] * b;
    }
  }
}

Matrix2x2 pauli_x_matrix() { return {Complex{0, 0}, Complex{1, 0}, Complex{1, 0}, Complex{0, 0}}; }
Matrix2x2 pauli_y_matrix() { return {Complex{0, 0}, Complex{0, -1}, Complex{0, 1}, Complex{0, 0}}; }
Matrix2x2 pauli_z_matrix() { return {Complex{1, 0}, Complex{0, 0}, Complex{0, 0}, Complex{-1, 0}}; }

Matrix2x2 hadamard_matrix() {
  constexpr double kInvSqrt2 = 0.70710678118654752440;
  return {Complex{kInvSqrt2, 0}, Complex{kInvSqrt2, 0}, Complex{kInvSqrt2, 0}, Complex{-kInvSqrt2, 0}};
}

Matrix2x2 rx_matrix(double theta) {
  const double c = std::cos(theta / 2.0);
  const double s = std::sin(theta / 2.0);
  return {Complex{c, 0}, Complex{0, -s}, Complex{0, -s}, Complex{c, 0}};
}

Matrix2x2 ry_matrix(double theta) {
  const double c = std::cos(theta / 2.0);
  const double s = std::sin(theta / 2.0);
  return {Complex{c, 0}, Complex{-s, 0}, Complex{s, 0}, Complex{c, 0}};
}

Matrix2x2 rz_matrix(double theta) {
  const Complex neg = std::exp(Complex{0, -theta / 2.0});
  const Complex pos = std::exp(Complex{0, theta / 2.0});
  return {neg, Complex{0, 0}, Complex{0, 0}, pos};
}

// Matrix for the single-qubit (non-controlled) gates.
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
  // qasm_parser only ever produces gate names from the supported set, so
  // reaching this indicates an internal inconsistency between the parser's
  // gate table and this dispatcher, not a user-facing error.
  throw std::logic_error("simulator_cpu: no matrix defined for gate '" + name + "'");
}

} // namespace

std::vector<std::string> run_circuit_and_sample(const ParsedCircuit &circuit, size_t num_shots) {
  std::vector<Complex> sv(1ULL << NUM_QUBITS, Complex(0.0, 0.0));
  sv[0] = Complex(1.0, 0.0);

  for (const auto &op : circuit.gates) {
    if (op.name == "cx") {
      apply_controlled_1q_matrix(sv, op.qubits[0], op.qubits[1], pauli_x_matrix());
    } else if (op.name == "cz") {
      apply_controlled_1q_matrix(sv, op.qubits[0], op.qubits[1], pauli_z_matrix());
    } else {
      apply_1q_matrix(sv, op.qubits[0], single_qubit_matrix(op.name, op.params));
    }
  }

  std::vector<double> probs(sv.size());
  for (size_t i = 0; i < sv.size(); ++i) {
    probs[i] = std::norm(sv[i]);
  }

  std::mt19937_64 rng{std::random_device{}()};
  std::discrete_distribution<size_t> dist(probs.begin(), probs.end());

  std::vector<std::string> results;
  results.reserve(num_shots);
  for (size_t s = 0; s < num_shots; ++s) {
    const size_t outcome = dist(rng);
    std::string bits(NUM_QUBITS, '0');
    for (size_t q = 0; q < NUM_QUBITS; ++q) {
      if ((outcome & (1ULL << q)) != 0) {
        bits[NUM_QUBITS - 1 - q] = '1';
      }
    }
    results.push_back(std::move(bits));
  }
  return results;
}
