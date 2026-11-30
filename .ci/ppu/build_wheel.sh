#!/usr/bin/env bash
set -euo pipefail
REPO_ROOT="$(git rev-parse --show-toplevel)"
export REPO_ROOT

export PPU_SDK="${PPU_SDK:-/usr/local/PPU_SDK}"
export PCCL_HOME="${PCCL_HOME:-/usr/local/pccl}"
source "$PPU_SDK/envsetup.sh"

source "$(dirname "$0")/sdk_env.sh"
source "$(dirname "$0")/install_pccl.sh"
source "$(dirname "$0")/ccache_env.sh"
pip install -r requirements.txt
pip install cmake==3.31.10
pip install numpy==2.1.0
source "$PCCL_HOME/envsetup.sh" release

export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
export USE_SAIL=1 USE_PCCL=1 USE_DISTRIBUTED=1
export USE_FLASH_ATTENTION=1 USE_MEM_EFF_ATTENTION=1
export PCCL_ROOT="$PCCL_HOME"
export PCCL_INCLUDE_DIR="$PCCL_HOME/include" PCCL_LIB_DIR="$PCCL_HOME/lib"
export PYTORCH_SAIL_ARCH="${PYTORCH_SAIL_ARCH:-ppu_10;ppu_15}"
export PYTORCH_VERSION=2.14.1 PYTORCH_BUILD_VERSION=2.14.1 PYTORCH_BUILD_NUMBER=0
export BUILD_CAFFE2=0 BUILD_TEST="${BUILD_TEST:-1}"
export MAX_JOBS="${MAX_JOBS:-128}" CMAKE_BUILD_PARALLEL_LEVEL="${MAX_JOBS:-128}"
unset TORCH_CUDA_ARCH_LIST CUDA_HOME CUDA_PATH CUDACXX USE_XNNPACK LD_PRELOAD
unset SAILIFY_INJECT_COMPAT_INCLUDE SAILIFY_IN_PLACE PYTHONPATH CMAKE_ARGS
unset BUILD_PYTHON_ONLY PYTORCH_EXTRA_INSTALL_REQUIREMENTS
export CMAKE_ARGS="-DPYTORCH_SAIL_ARCH=$PYTORCH_SAIL_ARCH"

BUILD_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/pytorch-sail-wheel.XXXXXX")"
export BUILD_ROOT
export SAILIFY_OUTPUT_DIR="$BUILD_ROOT/sail"
export WHEELHOUSE="$REPO_ROOT/dist"

export SKBUILD_EDITABLE_SKIP="$(python3 -c 'import os,sys; print(os.pathsep.join(str(f.path) for f in sys.meta_path if getattr(f, "path", None)))')"
cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT"
python3 -m tools.sailify --output-dir "$SAILIFY_OUTPUT_DIR" --inject-compat-include

cd "$SAILIFY_OUTPUT_DIR"
export PYTHONPATH="$SAILIFY_OUTPUT_DIR"
python3 -c 'import pathlib,torchgen.aoti.fallback_ops as m; p=pathlib.Path(m.__file__).resolve(); print(p); p.relative_to(pathlib.Path.cwd().resolve())'
mkdir -p "$WHEELHOUSE"

python3 -m pip wheel . -v --no-build-isolation --no-deps --no-cache-dir \
  --wheel-dir "$WHEELHOUSE"

cd "$REPO_ROOT"
unset PYTHONPATH SKBUILD_EDITABLE_SKIP
echo "[build_wheel] Done"