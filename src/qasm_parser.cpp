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

#include "qasm_parser.h"

#include <cctype>
#include <sstream>
#include <unordered_map>

namespace {

std::string trim(const std::string &s) {
  const auto begin = s.find_first_not_of(" \t\r\n");
  if (begin == std::string::npos) {
    return "";
  }
  const auto end = s.find_last_not_of(" \t\r\n");
  return s.substr(begin, end - begin + 1);
}

// Collapses runs of whitespace (including newlines pulled in from the
// original multi-line source) into single spaces, so the rest of the parser
// can assume statements are single-line.
std::string collapse_whitespace(const std::string &s) {
  std::string out;
  out.reserve(s.size());
  bool in_space = false;
  for (const char c : s) {
    if (std::isspace(static_cast<unsigned char>(c)) != 0) {
      if (!in_space && !out.empty()) {
        out += ' ';
      }
      in_space = true;
    } else {
      out += c;
      in_space = false;
    }
  }
  while (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }
  return out;
}

bool starts_with(const std::string &s, const std::string &prefix) {
  return s.compare(0, prefix.size(), prefix) == 0;
}

std::vector<std::string> split_csv(const std::string &s) {
  std::vector<std::string> parts;
  std::string current;
  for (const char c : s) {
    if (c == ',') {
      parts.push_back(trim(current));
      current.clear();
    } else {
      current += c;
    }
  }
  if (!trim(current).empty() || !parts.empty()) {
    parts.push_back(trim(current));
  }
  return parts;
}

// Parses a single qubit reference of the form "q[<index>]".
size_t parse_qubit_ref(const std::string &token) {
  const auto lb = token.find('[');
  const auto rb = token.find(']');
  if (lb == std::string::npos || rb == std::string::npos || rb < lb) {
    throw QasmParseError("cannot parse qubit reference: " + token);
  }
  try {
    return static_cast<size_t>(std::stoul(token.substr(lb + 1, rb - lb - 1)));
  } catch (const std::exception &) {
    throw QasmParseError("cannot parse qubit index: " + token);
  }
}

// Arity (qubits, params) for every gate this device supports.
const std::unordered_map<std::string, std::pair<size_t, size_t>> &gate_arity_table() {
  static const std::unordered_map<std::string, std::pair<size_t, size_t>> table = {
      {"x", {1, 0}}, {"y", {1, 0}}, {"z", {1, 0}}, {"h", {1, 0}},
      {"cx", {2, 0}}, {"cz", {2, 0}},
      {"rx", {1, 1}}, {"ry", {1, 1}}, {"rz", {1, 1}},
  };
  return table;
}

GateOp parse_gate_statement(const std::string &stmt) {
  const auto paren_open = stmt.find('(');
  std::string name;
  std::string rest;
  std::vector<double> params;

  if (paren_open != std::string::npos) {
    name = trim(stmt.substr(0, paren_open));
    const auto paren_close = stmt.find(')', paren_open);
    if (paren_close == std::string::npos) {
      throw QasmParseError("unterminated parameter list in: " + stmt);
    }
    const std::string params_str = stmt.substr(paren_open + 1, paren_close - paren_open - 1);
    for (const auto &piece : split_csv(params_str)) {
      try {
        params.push_back(std::stod(piece));
      } catch (const std::exception &) {
        throw QasmParseError("cannot parse gate parameter '" + piece + "' in: " + stmt);
      }
    }
    rest = trim(stmt.substr(paren_close + 1));
  } else {
    const auto first_space = stmt.find(' ');
    if (first_space == std::string::npos) {
      throw QasmParseError("cannot parse gate statement: " + stmt);
    }
    name = stmt.substr(0, first_space);
    rest = trim(stmt.substr(first_space));
  }

  const auto arity_it = gate_arity_table().find(name);
  if (arity_it == gate_arity_table().end()) {
    throw QasmUnsupportedError("unsupported gate: " + name);
  }
  const auto [expected_qubits, expected_params] = arity_it->second;

  std::vector<size_t> qubits;
  for (const auto &token : split_csv(rest)) {
    qubits.push_back(parse_qubit_ref(token));
  }

  if (qubits.size() != expected_qubits) {
    throw QasmParseError("gate '" + name + "' expects " + std::to_string(expected_qubits) +
                          " qubit(s) but got " + std::to_string(qubits.size()) + " in: " + stmt);
  }
  if (params.size() != expected_params) {
    throw QasmParseError("gate '" + name + "' expects " + std::to_string(expected_params) +
                          " parameter(s) but got " + std::to_string(params.size()) + " in: " + stmt);
  }

  return GateOp{name, std::move(qubits), std::move(params)};
}

} // namespace

ParsedCircuit parse_qasm2(const std::string &qasm) {
  // Strip `//` comments line by line before further processing.
  std::string stripped;
  stripped.reserve(qasm.size());
  {
    std::istringstream lines(qasm);
    std::string line;
    while (std::getline(lines, line)) {
      const auto comment_pos = line.find("//");
      if (comment_pos != std::string::npos) {
        line.erase(comment_pos);
      }
      stripped += line;
      stripped += '\n';
    }
  }

  // Split into ';'-terminated statements.
  std::vector<std::string> statements;
  {
    std::string current;
    for (const char c : stripped) {
      if (c == ';') {
        statements.push_back(current);
        current.clear();
      } else {
        current += c;
      }
    }
  }

  ParsedCircuit circuit;
  bool have_qreg = false;

  for (const auto &raw_stmt : statements) {
    const std::string stmt = collapse_whitespace(trim(raw_stmt));
    if (stmt.empty()) {
      continue;
    }
    if (starts_with(stmt, "OPENQASM") || starts_with(stmt, "include") ||
        starts_with(stmt, "barrier") || starts_with(stmt, "creg") ||
        starts_with(stmt, "measure")) {
      continue;
    }
    if (starts_with(stmt, "qreg")) {
      const auto lb = stmt.find('[');
      const auto rb = stmt.find(']');
      if (lb == std::string::npos || rb == std::string::npos || rb < lb) {
        throw QasmParseError("cannot parse qreg declaration: " + stmt);
      }
      try {
        circuit.num_qubits = static_cast<size_t>(std::stoul(stmt.substr(lb + 1, rb - lb - 1)));
      } catch (const std::exception &) {
        throw QasmParseError("cannot parse qreg size: " + stmt);
      }
      have_qreg = true;
      continue;
    }

    if (!have_qreg) {
      throw QasmParseError("gate statement before qreg declaration: " + stmt);
    }

    GateOp op = parse_gate_statement(stmt);
    for (const size_t q : op.qubits) {
      if (q >= circuit.num_qubits) {
        throw QasmParseError("qubit index out of declared register range: " + stmt);
      }
    }
    circuit.gates.push_back(std::move(op));
  }

  if (!have_qreg) {
    throw QasmParseError("missing qreg declaration");
  }
  return circuit;
}
