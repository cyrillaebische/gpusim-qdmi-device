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
 * @brief A template of a device implementation in C++.
 * A statevector simulator behind the QDMI interface, with the QDMI plumbing
 * in this file kept independent of the simulation engine: the submitted
 * OpenQASM 2.0 program is parsed (qasm_parser.h) into a backend-agnostic
 * ParsedCircuit, then executed by whichever engine CMake selected
 * (simulator_cpu.cpp or simulator_gpu.cu, see simulator.h) -- nothing in
 * this file needs to change when swapping engines.
 * @details In the end, all QDMI_ERROR_NOTIMPLEMENTED return codes should be
 * replaced by proper return codes.
 * For the documentation of the functions, see the official documentation.
 */

#include "gpusim_qdmi/device.h"
#include "qasm_parser.h"
#include "simulator.h"
#include <cstddef>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// ---------------------------------------------------------------------
// Auxiliary macros (verbatim pattern from the QDMI examples documentation)
// ---------------------------------------------------------------------

#define ADD_STRING_PROPERTY(prop_name, prop_value, prop, size, value,        \
                             size_ret)                                       \
  {                                                                          \
    if ((prop) == (prop_name)) {                                            \
      if ((value) != nullptr) {                                             \
        if ((size) < strlen(prop_value) + 1) {                              \
          return QDMI_ERROR_INVALIDARGUMENT;                                \
        }                                                                    \
        strncpy(static_cast<char *>(value), prop_value, size);               \
        static_cast<char *>(value)[size - 1] = '\0';                         \
      }                                                                      \
      if ((size_ret) != nullptr) {                                          \
        *(size_ret) = strlen(prop_value) + 1;                               \
      }                                                                      \
      return QDMI_SUCCESS;                                                   \
    }                                                                        \
  }

#define ADD_SINGLE_VALUE_PROPERTY(prop_name, prop_type, prop_value, prop,    \
                                   size, value, size_ret)                     \
  {                                                                          \
    if ((prop) == (prop_name)) {                                            \
      if ((value) != nullptr) {                                             \
        if ((size) < sizeof(prop_type)) {                                   \
          return QDMI_ERROR_INVALIDARGUMENT;                                \
        }                                                                    \
        *static_cast<prop_type *>(value) = (prop_value);                     \
      }                                                                      \
      if ((size_ret) != nullptr) {                                          \
        *(size_ret) = sizeof(prop_type);                                    \
      }                                                                      \
      return QDMI_SUCCESS;                                                   \
    }                                                                        \
  }

#define ADD_LIST_PROPERTY(prop_name, prop_type, prop_values, prop, size,     \
                           value, size_ret)                                  \
  {                                                                          \
    if ((prop) == (prop_name)) {                                            \
      if ((value) != nullptr) {                                             \
        if ((size) < (prop_values).size() * sizeof(prop_type)) {            \
          return QDMI_ERROR_INVALIDARGUMENT;                                \
        }                                                                    \
        memcpy(static_cast<void *>(value),                                   \
               static_cast<const void *>((prop_values).data()),              \
               (prop_values).size() * sizeof(prop_type));                    \
      }                                                                      \
      if ((size_ret) != nullptr) {                                          \
        *(size_ret) = (prop_values).size() * sizeof(prop_type);             \
      }                                                                      \
      return QDMI_SUCCESS;                                                   \
    }                                                                        \
  }

// ---------------------------------------------------------------------
// Opaque type implementations
// ---------------------------------------------------------------------

#ifdef __cplusplus
#include <cstddef>
#else
#include <stddef.h>
#endif

// The following line ignores the unused parameters in the functions.
// Please remove the following code block after populating the functions.
// NOLINTBEGIN(misc-unused-parameters,clang-diagnostic-unused-parameter)
#ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-parameter"
#endif
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#endif

enum class GPUSIM_SessionStatus { ALLOCATED, INITIALIZED };

/**
 * @brief Implementation of the GPUSIM_QDMI_Device_Session structure.
 * @details This structure can, e.g., be used to store a token to access an API.
 */
struct GPUSIM_QDMI_Device_Session_impl_d {
  GPUSIM_SessionStatus status = GPUSIM_SessionStatus::ALLOCATED;
};

/**
 * @brief Implementation of the GPUSIM_QDMI_Device_Job structure.
 * @details This structure can, e.g., be used to store the job id.
 */
struct GPUSIM_QDMI_Device_Job_impl_d {
  GPUSIM_QDMI_Device_Session session = nullptr;
  size_t id = 0;
  QDMI_Job_Status status = QDMI_JOB_STATUS_CREATED;
  QDMI_Program_Format format = QDMI_PROGRAM_FORMAT_QASM2;
  std::string program;
  ParsedCircuit parsed_circuit; // parsed from `program` at set_parameter time
  size_t num_shots = 1024;
  std::vector<std::string> shot_results; // one bitstring per shot
};

/**
 * @brief Implementation of the GPUSIM_QDMI_Site structure.
 * @details This structure can, e.g., be used to store the site id.
 */
struct GPUSIM_QDMI_Site_impl_d {
  size_t index;
};

/**
 * @brief Implementation of the GPUSIM_QDMI_Operation structure.
 * @details This structure can, e.g., be used to store the operation id.
 */
struct GPUSIM_QDMI_Operation_impl_d {
  const char *name;
  size_t num_qubits;
  size_t num_params;
};

// ---------------------------------------------------------------------
// Static device description: 4 qubits, linear coupling,
// {x, y, z, h, cx, cz, rx, ry, rz}
// ---------------------------------------------------------------------

namespace {

#ifdef GPUSIM_GPU_BACKEND
constexpr const char *DEVICE_NAME = "GPUSIM GPU cuStateVec Simulator";
constexpr const char *DEVICE_VERSION = "0.2.0-stage2-gpu";
#else
constexpr const char *DEVICE_NAME = "GPUSIM CPU Reference Simulator";
constexpr const char *DEVICE_VERSION = "0.2.0-stage2-cpu";
#endif

GPUSIM_QDMI_Site_impl_d SITE_STORAGE[NUM_QUBITS] = {{0}, {1}, {2}, {3}};
std::vector<GPUSIM_QDMI_Site> SITES = {&SITE_STORAGE[0], &SITE_STORAGE[1],
                                        &SITE_STORAGE[2], &SITE_STORAGE[3]};

// Mirrors the gate set qasm_parser.cpp / simulator_{cpu,gpu} actually
// support -- keep these two lists in sync.
GPUSIM_QDMI_Operation_impl_d OP_X{"x", 1, 0};
GPUSIM_QDMI_Operation_impl_d OP_Y{"y", 1, 0};
GPUSIM_QDMI_Operation_impl_d OP_Z{"z", 1, 0};
GPUSIM_QDMI_Operation_impl_d OP_H{"h", 1, 0};
GPUSIM_QDMI_Operation_impl_d OP_CX{"cx", 2, 0};
GPUSIM_QDMI_Operation_impl_d OP_CZ{"cz", 2, 0};
GPUSIM_QDMI_Operation_impl_d OP_RX{"rx", 1, 1};
GPUSIM_QDMI_Operation_impl_d OP_RY{"ry", 1, 1};
GPUSIM_QDMI_Operation_impl_d OP_RZ{"rz", 1, 1};
std::vector<GPUSIM_QDMI_Operation> OPERATIONS = {&OP_X,  &OP_Y,  &OP_Z,  &OP_H,  &OP_CX,
                                                  &OP_CZ, &OP_RX, &OP_RY, &OP_RZ};

// Flattened bidirectional linear chain: 0-1, 1-2, 2-3
std::vector<GPUSIM_QDMI_Site> COUPLING_MAP = {
    SITES[0], SITES[1], SITES[1], SITES[0], SITES[1],
    SITES[2], SITES[2], SITES[1], SITES[2], SITES[3], SITES[3], SITES[2]};

size_t next_job_id() {
  static size_t counter = 0;
  return ++counter;
}

} // namespace

// ---------------------------------------------------------------------
// QDMI Device Interface implementation
// ---------------------------------------------------------------------

int GPUSIM_QDMI_device_initialize() { return QDMI_SUCCESS; }

int GPUSIM_QDMI_device_finalize() { return QDMI_SUCCESS; }

int GPUSIM_QDMI_device_session_alloc(GPUSIM_QDMI_Device_Session *session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  *session = new GPUSIM_QDMI_Device_Session_impl_d;
  return QDMI_SUCCESS;
}

int GPUSIM_QDMI_device_session_init(GPUSIM_QDMI_Device_Session session) {
  if (session == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  // A simulator needs no credentials/handshake; initilaizatioon is trivial
  session->status = GPUSIM_SessionStatus::INITIALIZED;
  return QDMI_SUCCESS;
}

void GPUSIM_QDMI_device_session_free(GPUSIM_QDMI_Device_Session session) {
  delete session;
}

int GPUSIM_QDMI_device_session_set_parameter(GPUSIM_QDMI_Device_Session session,
                                         QDMI_Device_Session_Parameter param,
                                         const size_t size, const void *value) {
  if (session == nullptr ||
      (param >= QDMI_DEVICE_SESSION_PARAMETER_MAX &&
       param != QDMI_DEVICE_SESSION_PARAMETER_CUSTOM1 &&
       param != QDMI_DEVICE_SESSION_PARAMETER_CUSTOM2 &&
       param != QDMI_DEVICE_SESSION_PARAMETER_CUSTOM3 &&
       param != QDMI_DEVICE_SESSION_PARAMETER_CUSTOM4 &&
       param != QDMI_DEVICE_SESSION_PARAMETER_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  // no auth/base-url parameters are meaningful for a local simulator;
  // accept and ignore anything in the valid enum range
  return QDMI_SUCCESS;
}

int GPUSIM_QDMI_device_session_create_device_job(GPUSIM_QDMI_Device_Session session,
                                             GPUSIM_QDMI_Device_Job *job) {
  if (session == nullptr || job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (session->status != GPUSIM_SessionStatus::INITIALIZED) {
    return QDMI_ERROR_BADSTATE;
  }
  *job = new GPUSIM_QDMI_Device_Job_impl_d;
  (*job)->session = session;
  (*job)->id = next_job_id();
  (*job)->status = QDMI_JOB_STATUS_CREATED;
  return QDMI_SUCCESS;
}

void GPUSIM_QDMI_device_job_free(GPUSIM_QDMI_Device_Job job) {
  delete job;
}

int GPUSIM_QDMI_device_job_set_parameter(GPUSIM_QDMI_Device_Job job,
                                     const QDMI_Device_Job_Parameter param,
                                     const size_t size, const void *value) {
  if (job == nullptr ||
      (param >= QDMI_DEVICE_JOB_PARAMETER_MAX &&
       param != QDMI_DEVICE_JOB_PARAMETER_CUSTOM1 &&
       param != QDMI_DEVICE_JOB_PARAMETER_CUSTOM2 &&
       param != QDMI_DEVICE_JOB_PARAMETER_CUSTOM3 &&
       param != QDMI_DEVICE_JOB_PARAMETER_CUSTOM4 &&
       param != QDMI_DEVICE_JOB_PARAMETER_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->status != QDMI_JOB_STATUS_CREATED) {
    return QDMI_ERROR_BADSTATE;
  }
  switch (param) {
  case QDMI_DEVICE_JOB_PARAMETER_PROGRAMFORMAT:
    if (value != nullptr) {
      job->format = *static_cast<const QDMI_Program_Format *>(value);
    }
    return QDMI_SUCCESS;
  case QDMI_DEVICE_JOB_PARAMETER_PROGRAM:
    if (value != nullptr) {
      job->program.assign(static_cast<const char *>(value), size);
      ParsedCircuit parsed;
      try {
        parsed = parse_qasm2(job->program);
      } catch (const QasmUnsupportedError &) {
        return QDMI_ERROR_NOTSUPPORTED;
      } catch (const QasmParseError &) {
        return QDMI_ERROR_INVALIDARGUMENT;
      }
      if (parsed.num_qubits > NUM_QUBITS) {
        return QDMI_ERROR_NOTSUPPORTED;
      }
      job->parsed_circuit = std::move(parsed);
    }
    return QDMI_SUCCESS;
  case QDMI_DEVICE_JOB_PARAMETER_SHOTSNUM:
    if (value != nullptr) {
      job->num_shots = *static_cast<const size_t *>(value);
    }
    return QDMI_SUCCESS;
  default:
    return QDMI_ERROR_NOTSUPPORTED;
  }
}

int GPUSIM_QDMI_device_job_query_property(GPUSIM_QDMI_Device_Job job,
                                      const QDMI_Device_Job_Property prop,
                                      const size_t size, void *value,
                                      size_t *size_ret) {
  if (job == nullptr ||
      (prop >= QDMI_DEVICE_JOB_PROPERTY_MAX &&
       prop != QDMI_DEVICE_JOB_PROPERTY_CUSTOM1 &&
       prop != QDMI_DEVICE_JOB_PROPERTY_CUSTOM2 &&
       prop != QDMI_DEVICE_JOB_PROPERTY_CUSTOM3 &&
       prop != QDMI_DEVICE_JOB_PROPERTY_CUSTOM4 &&
       prop != QDMI_DEVICE_JOB_PROPERTY_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  ADD_SINGLE_VALUE_PROPERTY(QDMI_DEVICE_JOB_PROPERTY_ID, size_t, job->id, prop,
                             size, value, size_ret)
  ADD_SINGLE_VALUE_PROPERTY(QDMI_DEVICE_JOB_PROPERTY_PROGRAMFORMAT,
                             QDMI_Program_Format, job->format, prop, size,
                             value, size_ret)
  ADD_STRING_PROPERTY(QDMI_DEVICE_JOB_PROPERTY_PROGRAM, job->program.c_str(),
                       prop, size, value, size_ret)
  ADD_SINGLE_VALUE_PROPERTY(QDMI_DEVICE_JOB_PROPERTY_SHOTSNUM, size_t,
                             job->num_shots, prop, size, value, size_ret)
  return QDMI_ERROR_NOTSUPPORTED;
}

int GPUSIM_QDMI_device_job_submit(GPUSIM_QDMI_Device_Job job) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->status != QDMI_JOB_STATUS_CREATED) {
    return QDMI_ERROR_BADSTATE;
  }
  job->status = QDMI_JOB_STATUS_RUNNING;
  try {
    job->shot_results = run_circuit_and_sample(job->parsed_circuit, job->num_shots);
  } catch (const std::exception &) {
    job->status = QDMI_JOB_STATUS_FAILED;
    return QDMI_ERROR_FATAL;
  }
  job->status = QDMI_JOB_STATUS_DONE;
  return QDMI_SUCCESS;
}

int GPUSIM_QDMI_device_job_cancel(GPUSIM_QDMI_Device_Job job) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->status == QDMI_JOB_STATUS_DONE) {
    return QDMI_ERROR_BADSTATE; // nothing left to cancel
  }
  job->status = QDMI_JOB_STATUS_CANCELED;
  return QDMI_SUCCESS;
}

int GPUSIM_QDMI_device_job_check(GPUSIM_QDMI_Device_Job job,
                                  QDMI_Job_Status *status) {
  if (job == nullptr || status == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  *status = job->status;
  return QDMI_SUCCESS;
}

int GPUSIM_QDMI_device_job_wait(GPUSIM_QDMI_Device_Job job,
                                 const size_t timeout) {
  if (job == nullptr) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->status == QDMI_JOB_STATUS_CREATED) {
    return QDMI_ERROR_BADSTATE; // never submitted, nothing to wait on
  }
  // Both engines execute synchronously inside submit(), so by the time
  // wait() is reachable the job is already terminal (DONE/CANCELED/FAILED).
  return QDMI_SUCCESS;
}

int GPUSIM_QDMI_device_job_get_results(GPUSIM_QDMI_Device_Job job,
                                        QDMI_Job_Result result,
                                        const size_t size, void *data,
                                        size_t *size_ret) {
  if (job == nullptr ||
      (result >= QDMI_JOB_RESULT_MAX && result != QDMI_JOB_RESULT_CUSTOM1 &&
       result != QDMI_JOB_RESULT_CUSTOM2 && result != QDMI_JOB_RESULT_CUSTOM3 &&
       result != QDMI_JOB_RESULT_CUSTOM4 &&
       result != QDMI_JOB_RESULT_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  if (job->status != QDMI_JOB_STATUS_DONE) {
    return QDMI_ERROR_BADSTATE;
  }
  if (result == QDMI_JOB_RESULT_SHOTS) {
    std::ostringstream oss;
    for (size_t i = 0; i < job->shot_results.size(); ++i) {
      if (i != 0) {
        oss << ',';
      }
      oss << job->shot_results[i];
    }
    const std::string joined = oss.str();
    ADD_STRING_PROPERTY(QDMI_JOB_RESULT_SHOTS, joined.c_str(), result, size,
                         data, size_ret)
  }
  return QDMI_ERROR_NOTSUPPORTED;
}

int GPUSIM_QDMI_device_session_query_device_property(
    GPUSIM_QDMI_Device_Session session, const QDMI_Device_Property prop,
    const size_t size, void *value, size_t *size_ret) {
  if (session == nullptr ||
      (prop >= QDMI_DEVICE_PROPERTY_MAX &&
       prop != QDMI_DEVICE_PROPERTY_CUSTOM1 &&
       prop != QDMI_DEVICE_PROPERTY_CUSTOM2 &&
       prop != QDMI_DEVICE_PROPERTY_CUSTOM3 &&
       prop != QDMI_DEVICE_PROPERTY_CUSTOM4 &&
       prop != QDMI_DEVICE_PROPERTY_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  ADD_STRING_PROPERTY(QDMI_DEVICE_PROPERTY_NAME, DEVICE_NAME, prop, size,
                       value, size_ret)
  ADD_STRING_PROPERTY(QDMI_DEVICE_PROPERTY_VERSION, DEVICE_VERSION, prop,
                       size, value, size_ret)
  ADD_STRING_PROPERTY(QDMI_DEVICE_PROPERTY_LIBRARYVERSION, QDMI_VERSION, prop,
                       size, value, size_ret)
  ADD_SINGLE_VALUE_PROPERTY(QDMI_DEVICE_PROPERTY_QUBITSNUM, size_t,
                             NUM_QUBITS, prop, size, value, size_ret)
  ADD_LIST_PROPERTY(QDMI_DEVICE_PROPERTY_SITES, GPUSIM_QDMI_Site, SITES, prop,
                     size, value, size_ret)
  ADD_LIST_PROPERTY(QDMI_DEVICE_PROPERTY_OPERATIONS, GPUSIM_QDMI_Operation,
                     OPERATIONS, prop, size, value, size_ret)
  ADD_LIST_PROPERTY(QDMI_DEVICE_PROPERTY_COUPLINGMAP, GPUSIM_QDMI_Site,
                     COUPLING_MAP, prop, size, value, size_ret)
  return QDMI_ERROR_NOTSUPPORTED;
}

int GPUSIM_QDMI_device_session_query_site_property(
    GPUSIM_QDMI_Device_Session session, GPUSIM_QDMI_Site site,
    const QDMI_Site_Property prop, const size_t size, void *value,
    size_t *size_ret) {
  if (session == nullptr || site == nullptr ||
      (prop >= QDMI_SITE_PROPERTY_MAX &&
       prop != QDMI_SITE_PROPERTY_CUSTOM1 &&
       prop != QDMI_SITE_PROPERTY_CUSTOM2 &&
       prop != QDMI_SITE_PROPERTY_CUSTOM3 &&
       prop != QDMI_SITE_PROPERTY_CUSTOM4 &&
       prop != QDMI_SITE_PROPERTY_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  ADD_SINGLE_VALUE_PROPERTY(QDMI_SITE_PROPERTY_INDEX, size_t, site->index,
                             prop, size, value, size_ret)
  return QDMI_ERROR_NOTSUPPORTED;
}

int GPUSIM_QDMI_device_session_query_operation_property(
    GPUSIM_QDMI_Device_Session session, GPUSIM_QDMI_Operation operation,
    const size_t num_sites, const GPUSIM_QDMI_Site *sites,
    const size_t num_params, const double *params,
    const QDMI_Operation_Property prop, const size_t size, void *value,
    size_t *size_ret) {
  if (session == nullptr || operation == nullptr ||
      (prop >= QDMI_OPERATION_PROPERTY_MAX &&
       prop != QDMI_OPERATION_PROPERTY_CUSTOM1 &&
       prop != QDMI_OPERATION_PROPERTY_CUSTOM2 &&
       prop != QDMI_OPERATION_PROPERTY_CUSTOM3 &&
       prop != QDMI_OPERATION_PROPERTY_CUSTOM4 &&
       prop != QDMI_OPERATION_PROPERTY_CUSTOM5)) {
    return QDMI_ERROR_INVALIDARGUMENT;
  }
  ADD_STRING_PROPERTY(QDMI_OPERATION_PROPERTY_NAME, operation->name, prop,
                       size, value, size_ret)
  ADD_SINGLE_VALUE_PROPERTY(QDMI_OPERATION_PROPERTY_QUBITSNUM, size_t,
                             operation->num_qubits, prop, size, value,
                             size_ret)
  ADD_SINGLE_VALUE_PROPERTY(QDMI_OPERATION_PROPERTY_PARAMETERSNUM, size_t,
                             operation->num_params, prop, size, value,
                             size_ret)
  return QDMI_ERROR_NOTSUPPORTED;
}

// The following line ignores the unused parameters in the functions.
// Please remove the following code block after populating the functions.
// NOLINTEND(misc-unused-parameters,clang-diagnostic-unused-parameter)
#ifdef __clang__
#pragma clang diagnostic pop
#endif
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif
