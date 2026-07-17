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
 * @brief A small hand-rolled OpenQASM 2.0 parser for the subset this device
 * supports: a single `qreg`, the gates `x, y, z, h, cx, cz, rx, ry, rz`, and
 * `measure` statements (structurally accepted, otherwise ignored -- every
 * declared qubit is sampled at the end regardless). Shared by both the CPU
 * and GPU simulator engines; only gate *application* differs between them.
 */

#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

/// One gate application: a name from the supported gate set, the qubit
/// indices it acts on (control(s) followed by target for cx/cz), and any
/// numeric parameters (e.g. the rotation angle for rx/ry/rz).
struct GateOp {
  std::string name;
  std::vector<size_t> qubits;
  std::vector<double> params;
};

/// A fully parsed circuit: the qubit count declared by its `qreg`, and the
/// ordered list of gates to apply before sampling.
struct ParsedCircuit {
  size_t num_qubits = 0;
  std::vector<GateOp> gates;
};

/// Thrown for QASM the parser cannot make sense of at all (bad syntax,
/// malformed literals, missing qreg, out-of-range qubit references).
/// Maps to QDMI_ERROR_INVALIDARGUMENT.
class QasmParseError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Thrown for syntactically valid QASM that uses a gate outside this
/// device's supported set. Maps to QDMI_ERROR_NOTSUPPORTED.
class QasmUnsupportedError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
};

/// Parse an OpenQASM 2.0 program into a ParsedCircuit.
/// @throws QasmParseError on malformed QASM.
/// @throws QasmUnsupportedError on a gate outside {x,y,z,h,cx,cz,rx,ry,rz}.
ParsedCircuit parse_qasm2(const std::string &qasm);
