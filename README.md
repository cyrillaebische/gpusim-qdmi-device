<p align="center">
  <a href="https://www.meetiqm.com">
   <picture>
     <source media="(prefers-color-scheme: dark)" srcset="docs/_static/gpusim_logo_dark.svg">
     <img src="docs/_static/gpusim_logo.svg" alt="Logo" width="40%">
   </picture>
  </a>
</p>

# GPUSIM QDMI Device

A C++20 library that implements the [QDMI](https://github.com/Munich-Quantum-Software-Stack/qdmi)
Device interface for a statevector quantum circuit simulator, with both a CPU
reference engine and an optional GPU-accelerated engine (NVIDIA cuStateVec).
It ships a QDMI *driver* that can register several such devices (e.g. one CPU
build and one GPU build) side by side and route jobs to either by name, and a
PennyLane device (`examples/`) that talks to that driver the same way
`MQSSPennylaneDevice` talks to a real Munich Quantum Software Stack backend --
just locally, with no token or network required.

## Prerequisites

| | Required for | Notes |
|---|---|---|
| Linux | everything | developed/tested on Ubuntu 24.04; other distros likely work but aren't tested |
| CMake >= 3.24 | everything | `cmake --version` |
| A C++20 compiler (GCC or Clang) | everything | `scripts/setup.sh` can install one via conda/mamba if none is found |
| Python >= 3.10 | the PennyLane example | `python3 --version` |
| Internet access | the first `cmake` configure | QDMI itself (and GoogleTest, if tests are enabled) is pulled in via CMake `FetchContent` from GitHub. On a cluster, run the first configure on a node with internet (usually the login node); the resulting `build/`/`build-gpu/` directories can then be rebuilt offline |
| NVIDIA GPU + driver, CUDA Toolkit (`nvcc`) | the optional GPU backend | only if you want GPU-accelerated simulation; the CPU backend needs none of this |
| cuStateVec | the optional GPU backend | installed automatically from PyPI (`custatevec-cu12`) -- no NVIDIA account or manual download needed |

Nothing here requires root. The GPU backend is entirely optional -- everything
works with the CPU engine alone.

## Installation

### Option A: automatic (`scripts/setup.sh`)

```console
./scripts/setup.sh
```

This creates a `.venv/` and installs PennyLane into it, then configures and
builds the CPU device + driver (`build/`). If it finds `nvcc` on `PATH`, it
also installs cuStateVec from PyPI and builds the GPU device (`build-gpu/`),
registering both devices with the driver.

What it will *not* do: install a CUDA toolkit, GPU driver, or any system/apt
package -- on a shared machine those are managed by cluster admins or an
environment-module system (`module load cuda`, `module load gcc/...`), not
something a user script should touch. What it *will* do automatically, all
into repo-local and root-free locations: create the Python venv, `pip install`
PennyLane and cuStateVec, and -- only if the default C++ compiler doesn't
work with the `nvcc` it finds -- install a compatible `g++` via `conda`/
`mamba` into an isolated `.conda-toolchain/` prefix (this is the situation
where cluster nodes commonly have a system/module compiler too new or too old
for the CUDA release installed alongside it, and you may have no permission
to change either).

Useful flags (`scripts/setup.sh --help` for the full list):

```console
./scripts/setup.sh --skip-gpu                     # CPU-only, skip GPU entirely
./scripts/setup.sh --cuda-arch=80                  # target A100s explicitly (see below for why)
./scripts/setup.sh --cuda-host-compiler=/path/g++  # force a specific CUDA host compiler
```

### Option B: manual

```console
# 1. CPU device + driver (no GPU/CUDA involved)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DGPUSIM_BUILD_DRIVER=ON
cmake --build build -j

# 2. GPU device (optional; skip if you only want the CPU backend)
pip install custatevec-cu12
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DGPUSIM_ENABLE_GPU_BACKEND=ON \
  -DCUSTATEVEC_ROOT=<path to the installed 'cuquantum' package dir> \
  -DCMAKE_CUDA_ARCHITECTURES=<your GPU's architecture, or "native">
cmake --build build-gpu -j

# 3. Rebuild step 1 so the driver picks up the now-built GPU device (see
#    "Build order & CUDA architecture" below for why this order matters)
cmake -S . -B build -DGPUSIM_BUILD_DRIVER=ON
cmake --build build -j

# 4. Python dependencies for the example
pip install -r examples/requirements.txt
```

Note on step 2: `custatevec-cu12`'s wheel ships only the SONAME-versioned
`libcustatevec.so.<N>`, not the unversioned `libcustatevec.so` that CMake's
`find_library` looks for. If configure fails with "cuStateVec not found" even
though the package is installed, create that symlink yourself next to the
versioned file: `ln -s libcustatevec.so.<N> libcustatevec.so`.

### Build order & CUDA architecture

Two things particular to clusters:

- **Build order.** `driver/CMakeLists.txt` only lists the GPU device in the
  generated `qdmi.conf` if `build-gpu/src/libgpusim-qdmi-device.so` already
  exists *at the moment `build/` is configured*. Build `build-gpu/` first, or
  reconfigure `build/` afterwards (`scripts/setup.sh` and the manual steps
  above both do this in the right order already).
- **`CMAKE_CUDA_ARCHITECTURES=native`** (the default) resolves against
  whatever GPU is visible on the machine *running the configure step*. On a
  cluster, that's frequently a login node with no GPU at all (configure
  fails), or a GPU different from the one your job will actually run on. It
  can also simply fail outright if your CUDA toolkit doesn't yet support the
  specific architecture `native` detects. Prefer an explicit value matching
  your cluster's GPUs: 80 (A100), 86 (A6000/RTX 3090), 89 (L40/RTX 4090), 90
  (H100) -- or configure directly on an interactively-allocated GPU node.

## How to use
(After have bild the devices (.so) either via script or manually, see above)


```console
source .venv/bin/activate     # if you used scripts/setup.sh
python examples/b3_driver_multi_backend.py
```

This discovers every device the driver has registered (one or two, depending
on whether the GPU backend was built), runs a 4-qubit GHZ circuit on each via
a PennyLane device, and prints `qml.counts()` and `qml.expval(qml.PauliZ(0))`
for both.

Options: `--driver-lib`, `--conf`, `--shots` -- see `--help`.


`cmake`'s first configure needs internet access (see Prerequisites) -- run it
on the login node or any node with outbound access; the actual simulation run
(`python examples/b3_driver_multi_backend.py`) needs none. A typical job
script:

```bash
#!/bin/bash
#SBATCH --gres=gpu:1
source .venv/bin/activate
python examples/b3_driver_multi_backend.py
```


### Running on SLURM

TODO


### Tests

```console
cmake -S . -B build -DBUILD_GPUSIM_QDMI_TESTS=ON
cmake --build build -j
ctest --test-dir build
```

### Documentation

The full documentation, including project guides, a contributing guide, and
the C++ API reference, is available in the `docs/` directory and can be built
with [Doxygen](https://doxygen.nl/):

```console
cmake -S . -B build -DBUILD_GPUSIM_QDMI_DOCS=ON
cmake --build build --target gpusim_qdmi_device_docs
```

The documentation will be generated in the `build/docs/` directory; open its
`index.html` in a browser.

## Project structure

```
.
├── CMakeLists.txt          top-level build: options, FetchContent (QDMI, GoogleTest), subdirectories
├── cmake/                  GpuBackend.cmake (cuStateVec detection), ExternalDependencies.cmake
├── driver/                 the QDMI driver (routes jobs to whichever registered device by name)
├── src/                    the QDMI device itself: QASM2 parser + CPU/GPU statevector simulators
├── examples/               Python: PennyLane device + ctypes bindings to the driver
├── scripts/setup.sh        automatic build (see Installation)
├── test/                   C++ (GoogleTest) and Python tests
└── docs/                   Doxygen sources
```

### Reference implementation: `b3_driver_multi_backend.py`

- **`examples/driver/qdmi_example_driver.cpp`**
  - builds QDMI's driver binary `libgpusim-qdmi-device.so`
  - has `QDMI_driver_init()`, which reads the `qdmi.config` file
- **`qdmi.config`**
  - contains 1 line per device that we want to register, each line is a path to a `.so`-device-file
- **`libgpusim-qdmi-device.so`**
  - exposes a device-agnostic client API which the python binding `_qdmi_driver_binding.py` can call via ctypes
- **`_qdmi_driver_binding.py`**
  - `class QdmiDriverSession`
    - reads `qdmi.config`
    - sets a dummy "local" token
    - queries the session for every device in `qdmi.config` and reads their names into a dict
    - `submit_qasm()`: run QASM2 program by device-name, qasm-string and number of shots
    - closes and frees session, shuts down the driver
  - `load_driver_library()`
    - checks that the `.so` exists
    - declares `.restype` and `.argtypes` for every C function of QDMI (setup the ctypes functionality)
- **`_gpusim_pennylane_device.py`**
  - replacement of MQSS' `MQSSPennylaneDevice` adapter
- **`driver/CMakeLists.txt`**
  - adds the whole library `qdmi::example_driver` to the shared library `.so`
- **`src/simulator_gpu.cu`**
  - compiled when `GPUSIM_ENABLE_GPU_BACKEND=ON` in `CMakeLists.txt`
  - implements the same `run_circuit_and_sample()` as `simulator_cpu.cpp`
  - handles CUDA memory management
  - runs cuStateVec matrix applications and sampling
- **`src/`**
  - when the qdmi-job is submitted, `gpusim_device.cpp` calls `parse_qasm2()`
  - dispatches either to CPU or GPU simulators (`simulator_cpu.cpp` / `simulator_gpu.cu`)
- **returns:**
  - results flow back to `GpuSimPennylaneDevice.execute()`, which turns it into `qml.counts`, `qml.expval`, ...

## License

Apache-2.0 WITH LLVM-exception -- see [LICENSE](LICENSE).
