#!/usr/bin/env bash
# Builds gpusim-qdmi-device end to end: Python venv + PennyLane, the CPU
# device + driver, and (if a CUDA compiler is on PATH) the GPU device.
#
# What this script does NOT do, on purpose: install a CUDA toolkit or GPU
# driver. On a shared machine (e.g. a SLURM cluster) those are managed by
# the cluster admins / environment-module system -- almost never something
# a user can or should install themselves. If no CUDA compiler is found,
# this script skips the GPU build and tells you what to do instead (e.g.
# `module load cuda`).
#
# What it DOES install for you, all into repo-local, root-free locations
# (safe to delete, never touches system/module state): a Python venv with
# PennyLane, cuStateVec (a plain PyPI wheel), and -- if the compiler nvcc
# finds by default doesn't work -- a compatible g++ via conda/mamba into an
# isolated prefix. That last one matters on a cluster: nvcc pins a maximum
# supported host-compiler version per CUDA release, so whatever g++ happens
# to be first on PATH (module-loaded or not) may simply be too new, and you
# may not have permission to change the system/module default.
#
# Usage:
#   scripts/setup.sh [--skip-gpu] [--no-venv] [--cuda-arch=<arch>]
#                     [--cuda-host-compiler=<path>] [-j N]
#
#   --skip-gpu        Only build the CPU device + driver, even if a CUDA
#                      compiler is available.
#   --no-venv         Install Python deps into the currently active
#                      interpreter instead of creating .venv/. Use this if
#                      you already manage your own venv/conda environment.
#   --cuda-arch=ARCH  Value for -DCMAKE_CUDA_ARCHITECTURES (default:
#                      "native", which needs a GPU visible on the machine
#                      you run this script on). On a cluster, prefer an
#                      explicit value matching your GPUs if you configure
#                      from a login node without one, e.g. --cuda-arch=80
#                      (A100), 86 (A6000/3090), 89 (L40/4090), 90 (H100) --
#                      see the README for the full rationale.
#   --cuda-host-compiler=PATH
#                      Skip auto-detection and use this compiler as
#                      -DCMAKE_CUDA_HOST_COMPILER directly.
#   -j N               Parallel build jobs (default: nproc).
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

SKIP_GPU=0
USE_VENV=1
CUDA_ARCH="native"
CUDA_HOST_COMPILER=""
JOBS="$(nproc 2>/dev/null || echo 4)"

print_help() { sed -n '2,40p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help) print_help; exit 0 ;;
    --skip-gpu) SKIP_GPU=1; shift ;;
    --no-venv) USE_VENV=0; shift ;;
    --cuda-arch=*) CUDA_ARCH="${1#--cuda-arch=}"; shift ;;
    --cuda-host-compiler=*) CUDA_HOST_COMPILER="${1#--cuda-host-compiler=}"; shift ;;
    -j) JOBS="$2"; shift 2 ;;
    -j*) JOBS="${1#-j}"; shift ;;
    *)
      echo "unknown argument: $1 (see --help)" >&2
      exit 1
      ;;
  esac
done

log() { printf '\n\033[1;34m[setup]\033[0m %s\n' "$1"; }
warn() { printf '\n\033[1;33m[setup][warn]\033[0m %s\n' "$1"; }
die() {
  printf '\n\033[1;31m[setup][error]\033[0m %s\n' "$1" >&2
  exit 1
}

# Tries a trivial `nvcc -c` compile with the given host compiler (empty
# string = nvcc's own default), to cheaply check host-compiler
# compatibility before paying for a full project build.
nvcc_host_compiler_works() {
  local compiler="$1" tmpdir status
  tmpdir="$(mktemp -d)"
  printf 'int main(){return 0;}\n' > "$tmpdir/t.cu"
  if [[ -n "$compiler" ]]; then
    nvcc -ccbin="$compiler" -c "$tmpdir/t.cu" -o "$tmpdir/t.o" >"$tmpdir/log" 2>&1
  else
    nvcc -c "$tmpdir/t.cu" -o "$tmpdir/t.o" >"$tmpdir/log" 2>&1
  fi
  status=$?
  rm -rf "$tmpdir"
  return $status
}

# Installs a compiler toolchain into a repo-local conda/mamba env (no root,
# doesn't touch any system or module-provided compiler) and prints the g++
# binary's path on stdout. Returns nonzero if no conda/mamba is available or
# the install fails.
install_conda_gxx() {
  local mgr="" prefix="$REPO_ROOT/.conda-toolchain" candidate
  command -v mamba >/dev/null 2>&1 && mgr=mamba
  [[ -z "$mgr" ]] && command -v conda >/dev/null 2>&1 && mgr=conda
  if [[ -z "$mgr" ]]; then
    return 1
  fi

  if [[ ! -d "$prefix" ]]; then
    log "installing a compiler toolchain via $mgr into $prefix (isolated -- won't affect any system or module compiler)" >&2
    "$mgr" create -y -p "$prefix" -c conda-forge gxx=12 gcc=12 >"$prefix.log" 2>&1 || {
      warn "'$mgr create' failed (see $prefix.log)" >&2
      return 1
    }
  fi

  candidate="$(find "$prefix/bin" -maxdepth 1 -name '*g++*' 2>/dev/null | head -1)"
  [[ -z "$candidate" ]] && return 1
  printf '%s\n' "$candidate"
}

# --- 1. Sanity-check the tools we require but won't install for you -------
command -v cmake >/dev/null 2>&1 || die "cmake not found. Install it (e.g. 'module load cmake' on a cluster, or via conda/mamba: 'conda install -c conda-forge cmake') and re-run."
command -v python3 >/dev/null 2>&1 || die "python3 not found. Install it (e.g. 'module load python') and re-run."

CMAKE_VERSION="$(cmake --version | head -1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+')"
log "cmake ${CMAKE_VERSION} found"
PY_VERSION="$(python3 -c 'import sys; print(".".join(map(str, sys.version_info[:3])))')"
log "python ${PY_VERSION} found"

# A C++ compiler is required for both the CPU-only and GPU builds. If none
# is on PATH at all (not just "too new for nvcc" -- see step 3 for that),
# try to get one via conda/mamba before giving up, since on a cluster you
# may have no permission to install one system-wide or via modules.
CXX_COMPILER=""
if command -v c++ >/dev/null 2>&1 || command -v g++ >/dev/null 2>&1; then
  log "C++ compiler found on PATH"
else
  warn "no C++ compiler found on PATH -- trying to install one via conda/mamba"
  if CXX_COMPILER="$(install_conda_gxx)"; then
    log "using conda-installed compiler: $CXX_COMPILER"
  else
    die "no C++ compiler found and no conda/mamba available to install one. On a cluster, try 'module avail gcc' then 'module load gcc/<version>', or install conda/mamba yourself, then re-run."
  fi
fi

# --- 2. Python environment + PennyLane -------------------------------------
if [[ "$USE_VENV" -eq 1 ]]; then
  if [[ ! -d "$REPO_ROOT/.venv" ]]; then
    log "creating virtualenv at .venv (Ubuntu/Debian and most cluster Pythons refuse system-wide pip installs; --no-venv skips this if you already manage your own env)"
    python3 -m venv "$REPO_ROOT/.venv"
  fi
  # shellcheck disable=SC1091
  source "$REPO_ROOT/.venv/bin/activate"
fi

log "installing Python dependencies (examples/requirements.txt)"
python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet -r "$REPO_ROOT/examples/requirements.txt"

# --- 3. GPU backend (optional) ---------------------------------------------
# A GPU build failure is not fatal to this script -- it falls back to the
# CPU-only build rather than aborting, since e.g. an architecture mismatch
# (see --cuda-arch above) is a config problem, not a reason to give up on
# having a working CPU device.
GPU_BUILD=0
if [[ "$SKIP_GPU" -eq 1 ]]; then
  log "GPU build skipped (--skip-gpu)"
elif command -v nvcc >/dev/null 2>&1; then
  log "nvcc found ($(nvcc --version | tail -1)); building the GPU backend too"

  CUSTATEVEC_ROOT="$REPO_ROOT/.cuquantum-sdk/cuquantum"
  if [[ ! -d "$CUSTATEVEC_ROOT" ]]; then
    log "installing cuStateVec (custatevec-cu12 from PyPI -- no NVIDIA account or manual download needed)"
    python3 -m pip install --quiet --target "$REPO_ROOT/.cuquantum-sdk" custatevec-cu12
  fi
  # The wheel ships only the SONAME-versioned libcustatevec.so.<N>, not the
  # unversioned libcustatevec.so that CMake's find_library(custatevec) looks
  # for (that symlink is normally created by a system package manager, which
  # a plain pip install bypasses). Create it ourselves if missing.
  if [[ ! -e "$CUSTATEVEC_ROOT/lib/libcustatevec.so" ]]; then
    versioned_lib="$(find "$CUSTATEVEC_ROOT/lib" -maxdepth 1 -name 'libcustatevec.so.*' 2>/dev/null | sort -V | tail -1)"
    if [[ -n "$versioned_lib" ]]; then
      log "linking $(basename "$versioned_lib") -> libcustatevec.so"
      ln -s "$(basename "$versioned_lib")" "$CUSTATEVEC_ROOT/lib/libcustatevec.so"
    fi
  fi

  # Pick a host compiler nvcc actually accepts. --cuda-host-compiler always
  # wins; otherwise try nvcc's own default first (cheap trivial-file check,
  # not a full build) and only reach for conda/mamba if that fails.
  if [[ -z "$CUDA_HOST_COMPILER" ]]; then
    if nvcc_host_compiler_works ""; then
      log "nvcc's default host compiler works"
    else
      warn "nvcc rejects the default host compiler (common when a module-loaded or distro g++ is newer than this CUDA release supports) -- trying a conda/mamba-installed one"
      if candidate="$(install_conda_gxx)" && nvcc_host_compiler_works "$candidate"; then
        CUDA_HOST_COMPILER="$candidate"
        log "using conda-installed CUDA host compiler: $CUDA_HOST_COMPILER"
      else
        warn "could not find or install a host compiler nvcc accepts. GPU build will likely fail; re-run with --cuda-host-compiler=<path> once you find one (e.g. via 'module avail gcc')."
      fi
    fi
  fi

  CMAKE_GPU_ARGS=(
    -S "$REPO_ROOT" -B "$REPO_ROOT/build-gpu"
    -DCMAKE_BUILD_TYPE=Release
    -DGPUSIM_ENABLE_GPU_BACKEND=ON
    -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
    -DCUSTATEVEC_ROOT="$CUSTATEVEC_ROOT"
  )
  [[ -n "$CUDA_HOST_COMPILER" ]] && CMAKE_GPU_ARGS+=(-DCMAKE_CUDA_HOST_COMPILER="$CUDA_HOST_COMPILER")
  [[ -n "$CXX_COMPILER" ]] && CMAKE_GPU_ARGS+=(-DCMAKE_CXX_COMPILER="$CXX_COMPILER")

  log "configuring build-gpu/ (CMAKE_CUDA_ARCHITECTURES=${CUDA_ARCH})"
  if cmake "${CMAKE_GPU_ARGS[@]}" && cmake --build "$REPO_ROOT/build-gpu" -j "$JOBS"; then
    GPU_BUILD=1
  else
    warn "GPU build failed -- continuing with the CPU-only build. If you saw 'Unsupported gpu architecture', re-run with an explicit --cuda-arch=<value> matching your GPU (see 'scripts/setup.sh --help')."
  fi
else
  warn "no nvcc found -- skipping the GPU backend. On a SLURM cluster this is usually provided via environment modules: try 'module avail cuda' then 'module load cuda/<version>' and re-run this script. Continuing with the CPU-only build."
fi

# --- 4. CPU device + driver -------------------------------------------------
# Built *after* build-gpu/ on purpose: driver/CMakeLists.txt only registers
# the GPU device in the generated qdmi.conf if build-gpu/src/libgpusim-qdmi-device.so
# already exists at the point build/ is configured (see the README's "Build
# order & CUDA architecture" note).
log "configuring and building build/ (CPU device + driver)"
CMAKE_CPU_ARGS=(
  -S "$REPO_ROOT" -B "$REPO_ROOT/build"
  -DCMAKE_BUILD_TYPE=Release
  -DGPUSIM_BUILD_DRIVER=ON
)
[[ -n "$CXX_COMPILER" ]] && CMAKE_CPU_ARGS+=(-DCMAKE_CXX_COMPILER="$CXX_COMPILER")
cmake "${CMAKE_CPU_ARGS[@]}"
cmake --build "$REPO_ROOT/build" -j "$JOBS"

log "done."
if [[ "$GPU_BUILD" -eq 1 ]]; then
  echo "  Driver registered both the CPU and GPU devices (build/driver/qdmi.conf)."
else
  echo "  Driver registered the CPU device only (build/driver/qdmi.conf)."
fi
echo "  Run the example with:"
if [[ "$USE_VENV" -eq 1 ]]; then
  echo "    source .venv/bin/activate"
fi
echo "    python examples/b3_driver_multi_backend.py"
