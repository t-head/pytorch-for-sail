# Copyright (c) 2022-2026, T-HEAD (SHANGHAI) SEMICONDUCTOR CO., LTD.
# Welcome to the PyTorch setup.py.
# Environment variables you are probably interested in:
#
#   DEBUG
#     build with -O0 and -g (debug symbols)
#
#   REL_WITH_DEB_INFO
#     build with optimizations and -g (debug symbols)
#
#   USE_CUSTOM_DEBINFO="path/to/file1.cpp;path/to/file2.cpp"
#     build with debug info only for specified files
#
#   MAX_JOBS
#     maximum number of compile jobs we should use to compile your code
#
#   USE_CUDA=0
#     disables CUDA build
#
#   CFLAGS
#     flags to apply to both C and C++ files to be compiled (a quirk of setup.py
#     which we have faithfully adhered to in our build system is that CFLAGS
#     also applies to C++ files (unless CXXFLAGS is set), in contrast to the
#     default behavior of autogoo and cmake build systems.)
#
#     A specific flag that can be used is
#     -DHAS_TORCH_SHOW_DISPATCH_TRACE
#       build with dispatch trace that can be enabled with
#       TORCH_SHOW_DISPATCH_TRACE=1 at runtime.
#
#   CC
#     the C/C++ compiler to use
#
#   CMAKE_FRESH=1
#     force a fresh cmake configuration run, ignoring the existing cmake cache
#
#   CMAKE_ONLY=1
#     run cmake and stop; do not build the project
#
# Environment variables for feature toggles:
#
#   DEBUG_CUDA=1
#     if used in conjunction with DEBUG or REL_WITH_DEB_INFO, will also
#     build CUDA kernels with -lineinfo --source-in-ptx.  Note that
#     on CUDA 12 this may cause nvcc to OOM, so this is disabled by default.
#
#   USE_CUDNN=0
#     disables the cuDNN build
#
#   USE_CUSPARSELT=0
#     disables the cuSPARSELt build
#
#   USE_CUDSS=0
#     disables the cuDSS build
#
#   USE_CUFILE=0
#     disables the cuFile build
#
#   USE_FBGEMM=0
#     disables the FBGEMM build
#
#   USE_FBGEMM_GENAI=0
#     disables the FBGEMM GenAI build
#
#   USE_KINETO=0
#     disables usage of libkineto library for profiling
#
#   USE_NUMPY=0
#     disables the NumPy build
#
#   BUILD_TEST=0
#     disables the test build
#
#   USE_MKLDNN=0
#     disables use of MKLDNN
#
#   USE_MKLDNN_ACL
#     enables use of Compute Library backend for MKLDNN on Arm;
#     USE_MKLDNN must be explicitly enabled.
#
#   MKLDNN_CPU_RUNTIME
#     MKL-DNN threading mode: TBB or OMP (default)
#
#   USE_STATIC_MKL
#     Prefer to link with MKL statically - Unix only
#   USE_ITT=0
#     disable use of Intel(R) VTune Profiler's ITT functionality
#
#   USE_NNPACK=0
#     disables NNPACK build
#
#   USE_DISTRIBUTED=0
#     disables distributed (c10d, gloo, mpi, etc.) build
#
#   USE_TENSORPIPE=0
#     disables distributed Tensorpipe backend build
#
#   USE_GLOO=0
#     disables distributed gloo backend build
#
#   USE_MPI=0
#     disables distributed MPI backend build
#
#   USE_SYSTEM_NCCL=0
#     disables use of system-wide nccl (we will use our submoduled
#     copy in third_party/nccl)
#
#   USE_OPENMP=0
#     disables use of OpenMP for parallelization
#
#   USE_FLASH_ATTENTION=0
#     disables building flash attention for scaled dot product attention
#
#   USE_MEM_EFF_ATTENTION=0
#    disables building memory efficient attention for scaled dot product attention
#
#   BUILD_BINARY
#     enables the additional binaries/ build
#
#   ATEN_AVX512_256=TRUE
#     ATen AVX2 kernels can use 32 ymm registers, instead of the default 16.
#     This option can be used if AVX512 doesn't perform well on a machine.
#     The FBGEMM library also uses AVX512_256 kernels on Xeon D processors,
#     but it also has some (optimized) assembly code.
#
#   PYTORCH_BUILD_VERSION
#   PYTORCH_BUILD_NUMBER
#     specify the version of PyTorch, rather than the hard-coded version
#     in this file; used when we're building binaries for distribution
#
#   PYTORCH_SAIL_ARCH
#     specify which native PPU architectures to build for in SAIL mode.
#     ie `PYTORCH_SAIL_ARCH="ppu_10;ppu_15"`
#
#   TORCH_CUDA_ARCH_LIST
#     specify which CUDA architectures to build for.
#     ie `TORCH_CUDA_ARCH_LIST="6.0;7.0"`
#     These are not CUDA versions, instead, they specify what
#     classes of NVIDIA hardware we should generate PTX for.
#
#   TORCH_XPU_ARCH_LIST
#     specify which XPU architectures to build for.
#     ie `TORCH_XPU_ARCH_LIST="ats-m150,lnl-m"`
#
#   PYTORCH_ROCM_ARCH
#     specify which AMD GPU targets to build for.
#     ie `PYTORCH_ROCM_ARCH="gfx900;gfx906"`
#
#   ONNX_NAMESPACE
#     specify a namespace for ONNX built here rather than the hard-coded
#     one in this file; needed to build with other frameworks that share ONNX.
#
#   BLAS
#     BLAS to be used by Caffe2. Can be MKL, Eigen, ATLAS, FlexiBLAS, or OpenBLAS. If set
#     then the build will fail if the requested BLAS is not found, otherwise
#     the BLAS will be chosen based on what is found on your system.
#
#   MKL_THREADING
#     MKL threading mode: SEQ, TBB or OMP (default)
#
#   USE_ROCM_KERNEL_ASSERT=1
#     Enable kernel assert in ROCm platform
#
#   USE_LAYERNORM_FAST_RECIPROCAL
#     If set, enables the use of builtin functions for fast reciprocals (1/x) w.r.t.
#     layer normalization. Default: enabled.
#
#   USE_ROCM_CK_GEMM=1
#     Enable building CK GEMM backend in ROCm platform
#
#   USE_ROCM_CK_SDPA=1
#     Enable building CK SDPA backend in ROCm platform
#
# Environment variables we respect (these environment variables are
# conventional and are often understood/set by other software.)
#
#   CUDA_HOME (Linux/OS X)
#   CUDA_PATH (Windows)
#     specify where CUDA is installed; usually /usr/local/cuda or
#     /usr/local/cuda-x.y
#   CUDAHOSTCXX
#     specify a different compiler than the system one to use as the CUDA
#     host compiler for nvcc.
#
#   CUDA_NVCC_EXECUTABLE
#     Specify a NVCC to use. This is used in our CI to point to a cached nvcc
#
#   CUDNN_LIB_DIR
#   CUDNN_INCLUDE_DIR
#   CUDNN_LIBRARY
#     specify where cuDNN is installed
#
#   MIOPEN_LIB_DIR
#   MIOPEN_INCLUDE_DIR
#   MIOPEN_LIBRARY
#     specify where MIOpen is installed
#
#   PCCL_LIB_DIR
#   PCCL_INCLUDE_DIR
#     specify where PCCL is installed for SAIL builds
#
#   NCCL_LIB_DIR
#   NCCL_INCLUDE_DIR
#     specify where NCCL is installed for CUDA-compatible builds
#
#   ACL_ROOT_DIR
#     specify where Compute Library is installed
#
#   LIBRARY_PATH
#   LD_LIBRARY_PATH
#     we will search for libraries in these paths
#
#   ATEN_THREADING
#     ATen parallel backend to use for intra- and inter-op parallelism
#     possible values:
#       OMP - use OpenMP for intra-op and native backend for inter-op tasks
#       NATIVE - use native thread pool for both intra- and inter-op tasks
#
#   USE_SYSTEM_LIBS (work in progress)
#      Use system-provided libraries to satisfy the build dependencies.
#      When turned on, the following cmake variables will be toggled as well:
#        USE_SYSTEM_CPUINFO=ON
#        USE_SYSTEM_SLEEF=ON
#        USE_SYSTEM_GLOO=ON
#        BUILD_CUSTOM_PROTOBUF=OFF
#        USE_SYSTEM_EIGEN_INSTALL=ON
#        USE_SYSTEM_FP16=ON
#        USE_SYSTEM_PTHREADPOOL=ON
#        USE_SYSTEM_PSIMD=ON
#        USE_SYSTEM_FXDIV=ON
#        USE_SYSTEM_BENCHMARK=ON
#        USE_SYSTEM_ONNX=ON
#        USE_SYSTEM_XNNPACK=ON
#        USE_SYSTEM_PYBIND11=ON
#        USE_SYSTEM_NCCL=ON
#        USE_SYSTEM_NVTX=ON
#
#   USE_MIMALLOC
#      Static link mimalloc into C10, and use mimalloc in alloc_cpu & alloc_free.
#      By default, It is only enabled on Windows and AArch64.
#
#   BUILD_LIBTORCH_WHL
#      Builds libtorch.so and its dependencies as a wheel
#
#   BUILD_PYTHON_ONLY
#      Builds pytorch as a wheel using libtorch.so from a separate wheel
#
#   USE_NIGHTLY=VERSION
#      Skip cmake build and instead download and extract nightly PyTorch wheel
#      matching the specified version (e.g., USE_NIGHTLY="2.8.0.dev20250608+cpu")
#      into the local directory for development use

from __future__ import annotations

import os
import sys


if sys.platform == "win32" and sys.maxsize.bit_length() == 31:
    print(
        "32-bit Windows Python runtime is not supported. "
        "Please switch to 64-bit Python.",
        file=sys.stderr,
    )
    sys.exit(-1)

import platform


# Also update `project.requires-python` in pyproject.toml when changing this
python_min_version = (3, 10, 0)
python_min_version_str = ".".join(map(str, python_min_version))
if sys.version_info < python_min_version:
    print(
        f"You are using Python {platform.python_version()}. "
        f"Python >={python_min_version_str} is required.",
        file=sys.stderr,
    )
    sys.exit(-1)

import atexit  # noqa: E402
import filecmp  # noqa: E402
import glob  # noqa: E402
import importlib
import itertools
import json  # noqa: E402
import shutil
import subprocess
import sysconfig
import tempfile
import textwrap
import time  # noqa: E402
import zipfile
from collections import defaultdict
from pathlib import Path
from typing import Any, ClassVar, IO

import setuptools.command.bdist_wheel
import setuptools.command.build_ext
import setuptools.command.sdist  # noqa: E402
import setuptools.errors
from setuptools import Command, Extension, find_packages, setup
from setuptools.dist import Distribution


CWD = Path(__file__).absolute().parent

# Add the current directory to the Python path so that we can import `tools`.
# This is required when running this script with a PEP-517-enabled build backend.
#
# From the PEP-517 documentation: https://peps.python.org/pep-0517
#
# > When importing the module path, we do *not* look in the directory containing
# > the source tree, unless that would be on `sys.path` anyway (e.g. because it
# > is specified in `PYTHONPATH`).
#
sys.path.insert(0, str(CWD))  # this only affects the current process
# Add the current directory to PYTHONPATH so that we can import `tools` in subprocesses
os.environ["PYTHONPATH"] = os.pathsep.join(
    [
        str(CWD),
        os.getenv("PYTHONPATH", ""),
    ]
).rstrip(os.pathsep)

from tools.build_pytorch_libs import build_pytorch
from tools.generate_torch_version import get_torch_version
from tools.setup_helpers.cmake import CMake, CMakeValue
from tools.setup_helpers.env import (  # noqa: E402
    BUILD_DIR,
    build_type,
    IS_DARWIN,
    IS_LINUX,
    IS_WINDOWS,
)


def str2bool(value: str | None) -> bool:
    """Convert environment variables to boolean values."""
    if not value:
        return False
    if not isinstance(value, str):
        raise ValueError(
            f"Expected a string value for boolean conversion, got {type(value)}"
        )
    value = value.strip().lower()
    if value in (
        "1",
        "true",
        "t",
        "yes",
        "y",
        "on",
        "enable",
        "enabled",
        "found",
    ):
        return True
    if value in (
        "0",
        "false",
        "f",
        "no",
        "n",
        "off",
        "disable",
        "disabled",
        "notfound",
        "none",
        "null",
        "nil",
        "undefined",
        "n/a",
    ):
        return False
    raise ValueError(f"Invalid string value for boolean conversion: {value}")


def _get_package_path(package_name: str) -> Path:
    from importlib.util import find_spec

    spec = find_spec(package_name)
    if spec:
        # The package might be a namespace package, so get_data may fail
        try:
            loader = spec.loader
            if loader is not None:
                file_path = loader.get_filename()  # type: ignore[attr-defined]
                return Path(file_path).parent
        except AttributeError:
            pass
    return CWD / package_name


BUILD_LIBTORCH_WHL = str2bool(os.getenv("BUILD_LIBTORCH_WHL"))
BUILD_PYTHON_ONLY = str2bool(os.getenv("BUILD_PYTHON_ONLY"))

if BUILD_PYTHON_ONLY:
    os.environ["BUILD_LIBTORCHLESS"] = "ON"
    os.environ["LIBTORCH_LIB_PATH"] = (_get_package_path("torch") / "lib").as_posix()

################################################################################
# Parameters parsed from environment
################################################################################

VERBOSE_SCRIPT = str2bool(os.getenv("VERBOSE", "1"))
RUN_BUILD_DEPS = True
# see if the user passed a quiet flag to setup.py arguments and respect
# that in our parts of the build
EMIT_BUILD_WARNING = False
RERUN_CMAKE = str2bool(os.environ.pop("CMAKE_FRESH", None))
CMAKE_ONLY = str2bool(os.environ.pop("CMAKE_ONLY", None))
filtered_args = []
for i, arg in enumerate(sys.argv):
    if arg == "--cmake":
        RERUN_CMAKE = True
        continue
    if arg == "--cmake-only":
        # Stop once cmake terminates. Leave users a chance to adjust build
        # options.
        CMAKE_ONLY = True
        continue
    if arg == "rebuild" or arg == "build":
        arg = "build"  # rebuild is gone, make it build
        EMIT_BUILD_WARNING = True
    if arg == "develop":
        print(
            (
                "WARNING: Redirecting 'python setup.py develop' to 'pip install -e . -v --no-build-isolation',"
                " for more info see https://github.com/pytorch/pytorch/issues/152276"
            ),
            file=sys.stderr,
        )
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-e",
                ".",
                "-v",
                "--no-build-isolation",
            ],
            env={**os.environ},
        )
        sys.exit(result.returncode)
    if arg == "install":
        print(
            (
                "WARNING: Redirecting 'python setup.py install' to 'pip install . -v --no-build-isolation',"
                " for more info see https://github.com/pytorch/pytorch/issues/152276"
            ),
            file=sys.stderr,
        )
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", ".", "-v", "--no-build-isolation"],
            env={**os.environ},
        )
        sys.exit(result.returncode)
    if arg == "--":
        filtered_args += sys.argv[i:]
        break
    if arg == "-q" or arg == "--quiet":
        VERBOSE_SCRIPT = False
    if arg in ["clean", "dist_info", "egg_info", "sdist"]:
        RUN_BUILD_DEPS = False
    filtered_args.append(arg)
sys.argv = filtered_args

if VERBOSE_SCRIPT:

    def report(
        *args: Any, file: IO[str] = sys.stderr, flush: bool = True, **kwargs: Any
    ) -> None:
        print(*args, file=file, flush=flush, **kwargs)

else:

    def report(
        *args: Any, file: IO[str] = sys.stderr, flush: bool = True, **kwargs: Any
    ) -> None:
        pass

    # Make distutils respect --quiet too
    setuptools.distutils.log.warn = report  # type: ignore[attr-defined]

# Constant known variables used throughout this file
TORCH_DIR = CWD / "torch"
TORCH_LIB_DIR = TORCH_DIR / "lib"
THIRD_PARTY_DIR = CWD / "third_party"

# CMAKE: full path to python library
if IS_WINDOWS:
    CMAKE_PYTHON_LIBRARY = (
        Path(sysconfig.get_config_var("prefix"))
        / "libs"
        / f"python{sysconfig.get_config_var('VERSION')}.lib"
    )
    # Fix virtualenv builds
    if not CMAKE_PYTHON_LIBRARY.exists():
        CMAKE_PYTHON_LIBRARY = (
            Path(sys.base_prefix)
            / "libs"
            / f"python{sysconfig.get_config_var('VERSION')}.lib"
        )
else:
    CMAKE_PYTHON_LIBRARY = Path(
        sysconfig.get_config_var("LIBDIR")
    ) / sysconfig.get_config_var("INSTSONAME")


################################################################################
# Version, create_version_file, and package_name
################################################################################

TORCH_PACKAGE_NAME = os.getenv("TORCH_PACKAGE_NAME", "torch")
LIBTORCH_PKG_NAME = os.getenv("LIBTORCH_PACKAGE_NAME", "torch_no_python")
if BUILD_LIBTORCH_WHL:
    TORCH_PACKAGE_NAME = LIBTORCH_PKG_NAME

TORCH_VERSION = get_torch_version()
report(f"Building wheel {TORCH_PACKAGE_NAME}-{TORCH_VERSION}")

cmake = CMake()


def get_submodule_folders() -> list[Path]:
    git_modules_file = CWD / ".gitmodules"
    default_modules_path = [
        THIRD_PARTY_DIR / name
        for name in ["gloo", "cpuinfo", "onnx", "fbgemm", "cutlass3", "cutlass"]
    ]
    if not git_modules_file.exists():
        return default_modules_path
    with git_modules_file.open(encoding="utf-8") as f:
        return [
            CWD / line.partition("=")[-1].strip()
            for line in f
            if line.strip().startswith("path")
        ]


def check_submodules() -> None:
    def check_for_files(folder: Path, files: list[str]) -> None:
        if not any((folder / f).exists() for f in files):
            report("Could not find any of {} in {}".format(", ".join(files), folder))
            report("Did you run 'git submodule update --init --recursive'?")
            sys.exit(1)

    def not_exists_or_empty(folder: Path) -> bool:
        return not folder.exists() or (
            folder.is_dir() and next(folder.iterdir(), None) is None
        )

    if str2bool(os.getenv("USE_SYSTEM_LIBS")):
        return
    folders = get_submodule_folders()
    # If none of the submodule folders exists, try to initialize them
    if all(not_exists_or_empty(folder) for folder in folders):
        try:
            report(" --- Trying to initialize submodules")
            start = time.time()
            subprocess.check_call(
                ["git", "submodule", "update", "--init", "--recursive"], cwd=CWD
            )
            end = time.time()
            report(f" --- Submodule initialization took {end - start:.2f} sec")
        except Exception:
            report(" --- Submodule initialization failed")
            report("Please run:\n\tgit submodule update --init --recursive")
            sys.exit(1)
    for folder in folders:
        check_for_files(
            folder,
            [
                "CMakeLists.txt",
                "Makefile",
                "setup.py",
                "LICENSE",
                "LICENSE.md",
                "LICENSE.txt",
            ],
        )
    check_for_files(
        THIRD_PARTY_DIR / "fbgemm" / "external" / "asmjit",
        ["CMakeLists.txt"],
    )


# Windows has very bad support for symbolic links.
# Instead of using symlinks, we're going to copy files over
def mirror_files_into_torchgen() -> None:
    # (new_path, orig_path)
    # Directories are OK and are recursively mirrored.
    paths = [
        (
            CWD / "torchgen/packaged/ATen/native/native_functions.yaml",
            CWD / "aten/src/ATen/native/native_functions.yaml",
        ),
        (
            CWD / "torchgen/packaged/ATen/native/tags.yaml",
            CWD / "aten/src/ATen/native/tags.yaml",
        ),
        (
            CWD / "torchgen/packaged/ATen/templates",
            CWD / "aten/src/ATen/templates",
        ),
        (
            CWD / "torchgen/packaged/autograd",
            CWD / "tools/autograd",
        ),
        (
            CWD / "torchgen/packaged/autograd/templates",
            CWD / "tools/autograd/templates",
        ),
    ]
    for new_path, orig_path in paths:
        # Create the dirs involved in new_path if they don't exist
        if not new_path.exists():
            new_path.parent.mkdir(parents=True, exist_ok=True)

        # Copy the files from the orig location to the new location
        if orig_path.is_file():
            shutil.copyfile(orig_path, new_path)
            continue
        if orig_path.is_dir():
            if new_path.exists():
                # copytree fails if the tree exists already, so remove it.
                shutil.rmtree(new_path)
            shutil.copytree(orig_path, new_path)
            continue
        raise RuntimeError("Check the file paths in `mirror_files_into_torchgen()`")


def mirror_inductor_external_kernels() -> None:
    """
    Copy external kernels into Inductor so they are importable.
    """
    # CMake defaults USE_PPU to ON in this fork, while Python build scripts may
    # expose PPU mode only through PPU_SDK. Treat either indicator as PPU mode
    # so the unavailable CUTLASS CuTeDSL grouped-GEMM template is skipped.
    cuda_is_disabled = (
        not str2bool(os.getenv("USE_CUDA"))
        or str2bool(os.getenv("USE_PPU"))
        or bool(os.getenv("PPU_SDK"))
    )
    sail_mode = str2bool(os.getenv("USE_SAIL"))
    paths = [
        (
            CWD / "torch/_inductor/kernel/vendored_templates/cutedsl_grouped_gemm.py",
            CWD
            / "third_party/cutlass/examples/python/CuTeDSL/blackwell/grouped_gemm.py",
            True,
        ),
    ]
    for new_path, orig_path, allow_missing_if_cuda_is_disabled in paths:
        # Create the dirs involved in new_path if they don't exist
        if not new_path.exists():
            new_path.parent.mkdir(parents=True, exist_ok=True)
            # Add `__init__.py` for find_packages to see `new_path.parent` as a submodule
            (new_path.parent / "__init__.py").touch(exist_ok=True)

        # Copy the files from the orig location to the new location
        if orig_path.is_file():
            shutil.copyfile(orig_path, new_path)
            continue
        if orig_path.is_dir():
            if new_path.exists():
                # copytree fails if the tree exists already, so remove it.
                shutil.rmtree(new_path)
            shutil.copytree(orig_path, new_path)
            continue
        if (
            not orig_path.exists()
            and allow_missing_if_cuda_is_disabled
            and (cuda_is_disabled or sail_mode)
        ):
            continue
        raise RuntimeError(
            "Check the file paths in `mirror_inductor_external_kernels()`"
        )


# ATTENTION: THIS IS AI SLOP
def extract_variant_from_version(version: str) -> str:
    """Extract variant from version string, defaulting to 'cpu'."""
    import re

    variant_match = re.search(r"\+([^-\s,)]+)", version)
    return variant_match.group(1) if variant_match else "cpu"


# ATTENTION: THIS IS AI SLOP
def get_nightly_git_hash(version: str) -> str:
    """Download a nightly wheel and extract the git hash from its version.py file."""
    # Extract variant from version to construct correct URL
    variant = extract_variant_from_version(version)
    nightly_index_url = f"https://download.pytorch.org/whl/nightly/{variant}/"

    torch_version_spec = f"torch=={version}"

    # Create a temporary directory for downloading
    with tempfile.TemporaryDirectory(prefix="pytorch-hash-extract-") as temp_dir:
        temp_path = Path(temp_dir)

        # Download the wheel
        report(f"-- Downloading {version} wheel to extract git hash...")
        download_cmd = [
            "uvx",
            "pip",
            "download",
            "--index-url",
            nightly_index_url,
            "--pre",
            "--no-deps",
            "--dest",
            str(temp_path),
            torch_version_spec,
        ]

        result = subprocess.run(download_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"Failed to download {version} wheel for git hash extraction: {result.stderr}"
            )

        # Find the downloaded wheel file
        wheel_files = list(temp_path.glob("torch-*.whl"))
        if not wheel_files:
            raise RuntimeError(f"No torch wheel found after downloading {version}")

        wheel_file = wheel_files[0]

        # Extract the wheel and look for version.py
        with tempfile.TemporaryDirectory(
            prefix="pytorch-wheel-extract-"
        ) as extract_dir:
            extract_path = Path(extract_dir)

            with zipfile.ZipFile(wheel_file, "r") as zip_ref:
                zip_ref.extractall(extract_path)

            # Find torch directory and version.py
            torch_dirs = list(extract_path.glob("torch"))
            if not torch_dirs:
                torch_dirs = list(extract_path.glob("*/torch"))

            if not torch_dirs:
                raise RuntimeError(f"Could not find torch directory in {version} wheel")

            version_file = torch_dirs[0] / "version.py"
            if not version_file.exists():
                raise RuntimeError(f"Could not find version.py in {version} wheel")

            # Read and parse version.py to extract git_version (nightly branch commit)
            from ast import literal_eval

            nightly_commit = None
            with version_file.open(encoding="utf-8") as f:
                for line in f:
                    if line.strip().startswith("git_version"):
                        try:
                            # Parse the git_version assignment, e.g., git_version = "abc123def456"
                            nightly_commit = literal_eval(
                                line.partition("=")[2].strip()
                            )
                            break
                        except (ValueError, SyntaxError):
                            continue

            if not nightly_commit:
                raise RuntimeError(
                    f"Could not parse git_version from {version} wheel's version.py"
                )

            # Now fetch the nightly branch and extract the real source commit from the message
            report("-- Fetching nightly branch to extract source commit...")

            # Fetch only the nightly branch
            subprocess.check_call(["git", "fetch", "origin", "nightly"], cwd=str(CWD))

            # Get the commit message from the nightly commit
            commit_message = subprocess.check_output(
                ["git", "show", "--no-patch", "--format=%s", nightly_commit],
                cwd=str(CWD),
                text=True,
            ).strip()

            # Parse the commit message to extract the real hash
            # Format: "2025-08-06 nightly release (74a754aae98aabc2aca67e5edb41cc684fae9a82)"
            import re

            hash_match = re.search(r"\(([0-9a-fA-F]{40})\)", commit_message)
            if hash_match:
                real_commit = hash_match.group(1)
                report(f"-- Extracted source commit: {real_commit[:12]}...")
                return real_commit
            else:
                raise RuntimeError(
                    f"Could not parse commit hash from nightly commit message: {commit_message}"
                )


# ATTENTION: THIS IS AI SLOP
def get_latest_nightly_version(variant: str = "cpu") -> str:
    """Get the latest available nightly version using pip to query the PyTorch nightly index."""
    # Get the latest available nightly version for the specified variant
    nightly_index_url = f"https://download.pytorch.org/whl/nightly/{variant}/"

    # Run pip index to get available versions
    output = subprocess.check_output(
        [
            "uvx",
            "pip",
            "index",
            "versions",
            "--index-url",
            nightly_index_url,
            "--pre",
            "torch",
        ],
        text=True,
        timeout=30,
    )

    # Parse the first line to get the latest version
    # Format: "torch (2.9.0.dev20250806)" or "torch (2.9.0.dev20250806+cpu)"
    first_line = output.strip().split("\n")[0]
    if "(" in first_line and ")" in first_line:
        # Extract version from parentheses exactly as reported
        version = first_line.split("(")[1].split(")")[0]
        return version

    raise RuntimeError(f"Could not parse version from pip index output: {first_line}")


# ATTENTION: THIS IS AI SLOP
def download_and_extract_nightly_wheel(version: str) -> None:
    """Download and extract nightly PyTorch wheel for USE_NIGHTLY=VERSION builds."""

    # Extract variant from version (e.g., cpu, cu121, cu118, rocm5.7)
    variant = extract_variant_from_version(version)
    nightly_index_url = f"https://download.pytorch.org/whl/nightly/{variant}/"

    # Construct the full torch version spec
    torch_version_spec = f"torch=={version}"

    # Create a temporary directory for downloading
    with tempfile.TemporaryDirectory(prefix="pytorch-nightly-") as temp_dir:
        temp_path = Path(temp_dir)

        # Use pip to download the specific nightly wheel
        download_cmd = [
            "uvx",
            "pip",
            "download",
            "--index-url",
            nightly_index_url,
            "--pre",
            "--no-deps",
            "--dest",
            str(temp_path),
            torch_version_spec,
        ]

        report("-- Downloading nightly PyTorch wheel...")
        result = subprocess.run(download_cmd, capture_output=True, text=True)
        if result.returncode != 0:
            # Try to get the latest nightly version for the same variant to help the user
            variant = extract_variant_from_version(version)
            try:
                report(f"-- Detecting latest {variant} nightly version...")
                latest_version = get_latest_nightly_version(variant)
                error_msg = f"Failed to download nightly wheel for version {version}: {result.stderr.strip()}"
                error_msg += (
                    f"\n\nLatest available {variant} nightly version: {latest_version}"
                )
                error_msg += f'\nTry: USE_NIGHTLY="{latest_version}"'

                # Also get the git hash for the latest version
                git_hash = get_nightly_git_hash(latest_version)
                error_msg += f"\n\nIMPORTANT: You must checkout the matching source commit:\ngit checkout {git_hash}"
            except Exception:
                # If we can't get latest for this variant, try CPU as fallback
                try:
                    report("-- Detecting latest CPU nightly version...")
                    latest_version = get_latest_nightly_version("cpu")
                    error_msg = f"Failed to download nightly wheel for version {version}: {result.stderr.strip()}"
                    error_msg += f"\n\nCould not find {variant} nightlies. Latest available CPU nightly version: {latest_version}"
                    error_msg += f'\nTry: USE_NIGHTLY="{latest_version}"'
                except Exception:
                    error_msg = f"Failed to download nightly wheel for version {version}: {result.stderr.strip()}"
                    error_msg += "\n\nCould not determine latest nightly version. "
                    error_msg += "Check https://download.pytorch.org/whl/nightly/ for available versions."

            raise RuntimeError(error_msg)

        # Find the downloaded wheel file
        wheel_files = list(temp_path.glob("torch-*.whl"))
        if not wheel_files:
            raise RuntimeError("No torch wheel found after download")
        elif len(wheel_files) > 1:
            raise RuntimeError(f"Multiple torch wheels found: {wheel_files}")

        wheel_file = wheel_files[0]
        report(f"-- Downloaded wheel: {wheel_file.name}")

        # Extract the wheel
        with tempfile.TemporaryDirectory(
            prefix="pytorch-wheel-extract-"
        ) as extract_dir:
            extract_path = Path(extract_dir)

            # Use Python's zipfile to extract the wheel
            with zipfile.ZipFile(wheel_file, "r") as zip_ref:
                zip_ref.extractall(extract_path)

            # Find the torch directory in the extracted wheel
            torch_dirs = list(extract_path.glob("torch"))
            if not torch_dirs:
                # Sometimes the torch directory might be nested
                torch_dirs = list(extract_path.glob("*/torch"))

            if not torch_dirs:
                raise RuntimeError("Could not find torch directory in extracted wheel")

            source_torch_dir = torch_dirs[0]
            target_torch_dir = TORCH_DIR

            report(
                f"-- Extracting wheel contents from {source_torch_dir} to {target_torch_dir}"
            )

            # Copy the essential files from the wheel to our local directory
            # Based on the file listing logic from tools/nightly.py
            files_to_copy: list[Path] = []

            # Get platform-specific binary files
            if IS_LINUX:
                files_to_copy.extend(source_torch_dir.glob("*.so"))
                files_to_copy.extend(
                    (source_torch_dir / "lib").glob("*.so*")
                    if (source_torch_dir / "lib").exists()
                    else []
                )
            elif IS_DARWIN:
                files_to_copy.extend(source_torch_dir.glob("*.so"))
                files_to_copy.extend(
                    (source_torch_dir / "lib").glob("*.dylib")
                    if (source_torch_dir / "lib").exists()
                    else []
                )
            elif IS_WINDOWS:
                files_to_copy.extend(source_torch_dir.glob("*.pyd"))
                files_to_copy.extend(
                    (source_torch_dir / "lib").glob("*.lib")
                    if (source_torch_dir / "lib").exists()
                    else []
                )
                files_to_copy.extend(
                    (source_torch_dir / "lib").glob("*.dll")
                    if (source_torch_dir / "lib").exists()
                    else []
                )

            # Add essential directories and files
            essential_items = ["version.py", "bin", "include", "lib"]
            for item_name in essential_items:
                item_path = source_torch_dir / item_name
                if item_path.exists():
                    files_to_copy.append(item_path)

            # Add testing internal generated files
            testing_generated = source_torch_dir / "testing" / "_internal" / "generated"
            if testing_generated.exists():
                files_to_copy.append(testing_generated)

            # Copy all the files and directories
            for src_path in files_to_copy:
                rel_path = src_path.relative_to(source_torch_dir)
                dst_path = target_torch_dir / rel_path

                # Copy files and directories, preserving existing subdirectories
                if src_path.is_dir():
                    # Create destination directory if it doesn't exist
                    dst_path.mkdir(parents=True, exist_ok=True)
                    # Copy individual entries from source directory
                    for src_item in src_path.iterdir():
                        dst_item = dst_path / src_item.name
                        if src_item.is_dir():
                            # Recursively copy subdirectories (this will preserve existing ones)
                            shutil.copytree(src_item, dst_item, dirs_exist_ok=True)
                        else:
                            # Copy individual files, overwriting existing ones
                            shutil.copy2(src_item, dst_item)
                else:
                    # For files, remove existing and copy new
                    if dst_path.exists():
                        dst_path.unlink()
                    dst_path.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src_path, dst_path)

                report(f"   Copied {rel_path}")

    report("-- Nightly wheel extraction completed")


# all the work we need to do _before_ setup runs
def build_deps() -> None:
    report(f"-- Building version {TORCH_VERSION}")

    # ATTENTION: THIS IS AI SLOP
    # Check for USE_NIGHTLY=VERSION to bypass normal build and download nightly wheel
    nightly_version = os.getenv("USE_NIGHTLY")
    if nightly_version is not None:
        import re

        if (
            nightly_version == ""
            or nightly_version == "cpu"
            or re.match(r"^cu\d+$", nightly_version)
            or re.match(r"^rocm\d+\.\d+$", nightly_version)
        ):
            # Empty string or variant-only specification, show error with latest version
            variant = "cpu" if nightly_version == "" else nightly_version
            report(f"-- Detecting latest {variant} nightly version...")
            latest_version = get_latest_nightly_version(variant)
            # Also get the git hash to tell user which commit to checkout
            git_hash = get_nightly_git_hash(latest_version)

            if nightly_version == "":
                error_msg = f"USE_NIGHTLY cannot be empty. Latest available version: {latest_version}\n"
            else:
                error_msg = (
                    "USE_NIGHTLY requires a specific version, not just a variant. "
                    "Latest available {nightly_version} version: {latest_version}\n"
                )

            error_msg += f'Try: USE_NIGHTLY="{latest_version}"'
            error_msg += f"\n\nIMPORTANT: You must checkout the matching source commit for this binary:\ngit checkout {git_hash}"
            raise RuntimeError(error_msg)
        else:
            # Full version specification
            report(
                f"-- USE_NIGHTLY={nightly_version} detected, downloading nightly wheel"
            )
            download_and_extract_nightly_wheel(nightly_version)
            return

    check_submodules()
    check_pydep("yaml", "pyyaml")
    # Must precede CMake in SAIL mode: gloo's Sailify.cmake looks for a
    # `sailify` program at configure time. CUDA-compatible builds do not use
    # gloo_hg and must not depend on the sailify submodule.
    if str2bool(os.getenv("USE_SAIL")):
        _ensure_sailify_command()
    build_pytorch(
        version=TORCH_VERSION,
        cmake_python_library=CMAKE_PYTHON_LIBRARY.as_posix(),
        build_python=not BUILD_LIBTORCH_WHL,
        rerun_cmake=RERUN_CMAKE,
        cmake_only=CMAKE_ONLY,
        cmake=cmake,
    )

    if CMAKE_ONLY:
        report(
            'Finished running cmake. Run "ccmake build" or '
            '"cmake-gui build" to adjust build options and '
            '"python -m pip install --no-build-isolation -v ." to build.'
        )
        sys.exit()

    # Use copies instead of symbolic files.
    # Windows has very poor support for them.
    sym_files = [
        CWD / "tools/shared/_utils_internal.py",
        CWD / "torch/utils/benchmark/utils/valgrind_wrapper/callgrind.h",
        CWD / "torch/utils/benchmark/utils/valgrind_wrapper/valgrind.h",
    ]
    orig_files = [
        CWD / "torch/_utils_internal.py",
        CWD / "third_party/valgrind-headers/callgrind.h",
        CWD / "third_party/valgrind-headers/valgrind.h",
    ]
    for sym_file, orig_file in zip(sym_files, orig_files):
        same = False
        if sym_file.exists():
            if filecmp.cmp(sym_file, orig_file):
                same = True
            else:
                sym_file.unlink()
        if not same:
            shutil.copyfile(orig_file, sym_file)


################################################################################
# Building dependent libraries
################################################################################

missing_pydep = """
Missing build dependency: Unable to `import {importname}`.
Please install it via `conda install {module}` or `pip install {module}`
""".strip()


def check_pydep(importname: str, module: str) -> None:
    try:
        importlib.import_module(importname)
    except ImportError as e:
        raise RuntimeError(
            missing_pydep.format(importname=importname, module=module)
        ) from e


class build_ext(setuptools.command.build_ext.build_ext):
    def _wrap_headers_with_macro(self, include_dir: Path) -> None:
        """Wrap all header files with #if !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION).

        Excludes:
        - torch/headeronly/*
        - torch/csrc/stable/*
        - torch/csrc/inductor/aoti_torch/c/ (only shim headers)
        - torch/csrc/inductor/aoti_torch/generated/

        This method is idempotent - it will not wrap headers that are already wrapped.
        """
        header_extensions = (".h", ".hpp", ".cuh")
        header_files = [
            f for ext in header_extensions for f in include_dir.rglob(f"*{ext}")
        ]

        # Paths to exclude from wrapping (relative to include_dir)
        exclude_dir_patterns = [
            "torch/headeronly/",
            "torch/csrc/stable/",
            "torch/csrc/inductor/aoti_torch/c/",
            "torch/csrc/inductor/aoti_torch/generated/",
        ]

        # Marker to detect if a header is already wrapped
        wrap_start_marker = (
            "#if !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)\n"
        )

        for header_file in header_files:
            rel_path = header_file.relative_to(include_dir).as_posix()

            if any(rel_path.startswith(pattern) for pattern in exclude_dir_patterns):
                report(f"Skipping header: {rel_path}")
                continue

            original_content = header_file.read_text(encoding="utf-8")

            # Check if already wrapped (idempotency check)
            if original_content.startswith(wrap_start_marker):
                report(f"Already wrapped, skipping: {rel_path}")
                continue

            wrapped_content = (
                wrap_start_marker
                + f"{original_content}"
                + "\n#else\n"
                + '#error "This file should not be included when either TORCH_STABLE_ONLY or TORCH_TARGET_VERSION is defined."\n'
                + "#endif  // !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)\n"
            )

            header_file.write_text(wrapped_content, encoding="utf-8")
            report(f"Wrapped header: {rel_path}")

    def _copy_ppu_compat_headers(self) -> None:
        src = CWD / ".ppu_compat"
        if not src.is_dir():
            return
        build_lib = Path(self.build_lib)
        dst = build_lib / "torch" / "include" / ".ppu_compat"
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.h"):
            shutil.copy2(f, dst / f.name)
        # Keep the old torch/.ppu_compat path reachable for downstream consumers.
        legacy = build_lib / "torch" / ".ppu_compat"
        if legacy.is_symlink():
            legacy.unlink()
        elif legacy.is_dir():
            shutil.rmtree(legacy)
        legacy.symlink_to("include/.ppu_compat", target_is_directory=True)

    def _embed_libomp(self) -> None:
        # Copy libiomp5.dylib/libomp.dylib inside the wheel package on MacOS
        build_lib = Path(self.build_lib)
        build_torch_lib_dir = build_lib / "torch" / "lib"
        build_torch_include_dir = build_lib / "torch" / "include"
        libtorch_cpu_path = build_torch_lib_dir / "libtorch_cpu.dylib"
        if not libtorch_cpu_path.exists():
            return
        # Parse libtorch_cpu load commands
        otool_cmds = (
            subprocess.check_output(["otool", "-l", str(libtorch_cpu_path)])
            .decode("utf-8")
            .split("\n")
        )
        rpaths: list[str] = []
        libs: list[str] = []
        for idx, line in enumerate(otool_cmds):
            if line.strip() == "cmd LC_LOAD_DYLIB":
                lib_name = otool_cmds[idx + 2].strip()
                assert lib_name.startswith("name ")
                libs.append(lib_name.split(" ", 1)[1].rsplit("(", 1)[0][:-1])

            if line.strip() == "cmd LC_RPATH":
                rpath = otool_cmds[idx + 2].strip()
                assert rpath.startswith("path ")
                rpaths.append(rpath.split(" ", 1)[1].rsplit("(", 1)[0][:-1])

        omplib_path: str = get_cmake_cache_vars()["OpenMP_libomp_LIBRARY"]  # type: ignore[assignment]
        omplib_name: str = get_cmake_cache_vars()["OpenMP_C_LIB_NAMES"]  # type: ignore[assignment]
        omplib_name += ".dylib"
        omplib_rpath_path = os.path.join("@rpath", omplib_name)

        # This logic is fragile and checks only two cases:
        # - libtorch_cpu depends on `@rpath/libomp.dylib`e (happens when built inside miniconda environment)
        # - libtorch_cpu depends on `/abs/path/to/libomp.dylib` (happens when built with libomp from homebrew)
        if not any(c in libs for c in [omplib_path, omplib_rpath_path]):
            return

        # Copy libomp/libiomp5 from rpath locations
        target_lib = build_torch_lib_dir / omplib_name
        libomp_relocated = False
        install_name_tool_args: list[str] = []
        for rpath in rpaths:
            source_lib = os.path.join(rpath, omplib_name)
            if not os.path.exists(source_lib):
                continue
            self.copy_file(source_lib, target_lib)
            # Delete old rpath and add @loader_lib to the rpath
            # This should prevent deallocate from attempting to package another instance
            # of OpenMP library in torch wheel as well as loading two libomp.dylib into
            # the address space, as libraries are cached by their unresolved names
            install_name_tool_args = [
                "-rpath",
                rpath,
                "@loader_path",
            ]
            libomp_relocated = True
            break
        if not libomp_relocated and os.path.exists(omplib_path):
            self.copy_file(omplib_path, target_lib)
            install_name_tool_args = [
                "-change",
                omplib_path,
                omplib_rpath_path,
            ]
            if "@loader_path" not in rpaths:
                install_name_tool_args += [
                    "-add_rpath",
                    "@loader_path",
                ]
            libomp_relocated = True
        if libomp_relocated:
            install_name_tool_args = [
                "install_name_tool",
                *install_name_tool_args,
                str(libtorch_cpu_path),
            ]
            subprocess.check_call(install_name_tool_args)
        # Copy omp.h from OpenMP_C_FLAGS and copy it into include folder
        omp_cflags: str = get_cmake_cache_vars()["OpenMP_C_FLAGS"]  # type: ignore[assignment]
        if not omp_cflags:
            return
        for include_dir in [
            Path(f.removeprefix("-I"))
            for f in omp_cflags.split(" ")
            if f.startswith("-I")
        ]:
            omp_h = include_dir / "omp.h"
            if not omp_h.exists():
                continue
            target_omp_h = build_torch_include_dir / "omp.h"
            self.copy_file(omp_h, target_omp_h)
            break

    def run(self) -> None:
        # Report build options. This is run after the build completes so # `CMakeCache.txt` exists
        # and we can get an accurate report on what is used and what is not.
        cmake_cache_vars = get_cmake_cache_vars()
        if cmake_cache_vars["USE_NUMPY"]:
            report("-- Building with NumPy bindings")
        else:
            report("-- NumPy not found")
        if cmake_cache_vars["USE_CUDNN"]:
            report(
                "-- Detected cuDNN at "
                f"{cmake_cache_vars['CUDNN_LIBRARY']}, "
                f"{cmake_cache_vars['CUDNN_INCLUDE_DIR']}"
            )
        else:
            report("-- Not using cuDNN")
        if cmake_cache_vars["USE_CUDA"]:
            report(f"-- Detected CUDA at {cmake_cache_vars['CUDA_TOOLKIT_ROOT_DIR']}")
        else:
            report("-- Not using CUDA")
        if cmake_cache_vars["USE_XPU"]:
            report(f"-- Detected XPU runtime at {cmake_cache_vars['SYCL_LIBRARY_DIR']}")
        else:
            report("-- Not using XPU")
        if cmake_cache_vars["USE_MKLDNN"]:
            report("-- Using MKLDNN")
            if cmake_cache_vars["USE_MKLDNN_ACL"]:
                report("-- Using Compute Library for the Arm architecture with MKLDNN")
            else:
                report(
                    "-- Not using Compute Library for the Arm architecture with MKLDNN"
                )
            if cmake_cache_vars["USE_MKLDNN_CBLAS"]:
                report("-- Using CBLAS in MKLDNN")
            else:
                report("-- Not using CBLAS in MKLDNN")
        else:
            report("-- Not using MKLDNN")
        if cmake_cache_vars["USE_NCCL"] and cmake_cache_vars["USE_SYSTEM_NCCL"]:
            report(
                "-- Using system provided NCCL library at "
                f"{cmake_cache_vars['NCCL_LIBRARIES']}, "
                f"{cmake_cache_vars['NCCL_INCLUDE_DIRS']}"
            )
        elif cmake_cache_vars["USE_NCCL"]:
            report("-- Building NCCL library")
        else:
            report("-- Not using NCCL")
        if cmake_cache_vars["USE_DISTRIBUTED"]:
            if IS_WINDOWS:
                report("-- Building without distributed package")
            else:
                report("-- Building with distributed package: ")
                report(f"  -- USE_TENSORPIPE={cmake_cache_vars['USE_TENSORPIPE']}")
                report(f"  -- USE_GLOO={cmake_cache_vars['USE_GLOO']}")
                report(f"  -- USE_MPI={cmake_cache_vars['USE_OPENMPI']}")
        else:
            report("-- Building without distributed package")
        if cmake_cache_vars["STATIC_DISPATCH_BACKEND"]:
            report(
                "-- Using static dispatch with "
                f"backend {cmake_cache_vars['STATIC_DISPATCH_BACKEND']}"
            )
        if cmake_cache_vars["USE_LIGHTWEIGHT_DISPATCH"]:
            report("-- Using lightweight dispatch")

        if cmake_cache_vars["USE_ITT"]:
            report("-- Using ITT")
        else:
            report("-- Not using ITT")

        super().run()

        # Wrap headers with TORCH_STABLE_ONLY and TORCH_TARGET_VERSION guards
        build_lib = Path(self.build_lib)
        build_torch_include_dir = build_lib / "torch" / "include"
        if build_torch_include_dir.exists():
            report(
                "-- Wrapping header files with if !defined(TORCH_STABLE_ONLY) && !defined(TORCH_TARGET_VERSION)"
            )
            self._wrap_headers_with_macro(build_torch_include_dir)

        if str2bool(os.getenv("USE_SAIL")):
            self._copy_ppu_compat_headers()

        if IS_DARWIN:
            self._embed_libomp()

        # Copy the essential export library to compile C++ extensions.
        if IS_WINDOWS:
            build_temp = Path(self.build_temp)
            build_lib = Path(self.build_lib)

            ext_filename = self.get_ext_filename("_C")
            lib_filename = ".".join(ext_filename.split(".")[:-1]) + ".lib"

            export_lib = build_temp / "torch" / "csrc" / lib_filename
            target_lib = build_lib / "torch" / "lib" / "_C.lib"

            # Create "torch/lib" directory if not exists.
            # (It is not created yet in "develop" mode.)
            target_dir = target_lib.parent
            target_dir.mkdir(parents=True, exist_ok=True)
            self.copy_file(export_lib, target_lib)

    def build_extensions(self) -> None:
        self.create_compile_commands()

        super().build_extensions()

    def get_outputs(self) -> list[str]:
        outputs = super().get_outputs()
        outputs.append(os.path.join(self.build_lib, "caffe2"))
        report(f"setup.py::get_outputs returning {outputs}")
        return outputs

    def create_compile_commands(self) -> None:
        def load(file: Path) -> list[dict[str, Any]]:
            return json.loads(file.read_text(encoding="utf-8"))

        ninja_files = (CWD / BUILD_DIR).glob("*compile_commands.json")
        cmake_files = (CWD / "torch" / "lib" / "build").glob("*/compile_commands.json")
        all_commands = [
            entry
            for f in itertools.chain(ninja_files, cmake_files)
            for entry in load(f)
        ]

        # cquery does not like c++ compiles that start with gcc.
        # It forgets to include the c++ header directories.
        # We can work around this by replacing the gcc calls that python
        # setup.py generates with g++ calls instead
        for command in all_commands:
            if command["command"].startswith("gcc "):
                command["command"] = "g++ " + command["command"][4:]

        new_contents = json.dumps(all_commands, indent=2)
        contents = ""
        compile_commands_json = CWD / "compile_commands.json"
        if compile_commands_json.exists():
            contents = compile_commands_json.read_text(encoding="utf-8")
        if contents != new_contents:
            compile_commands_json.write_text(new_contents, encoding="utf-8")


class bdist_wheel(setuptools.command.bdist_wheel.bdist_wheel):
    def write_wheelfile(self, *args: Any, **kwargs: Any) -> None:
        super().write_wheelfile(*args, **kwargs)

        if BUILD_LIBTORCH_WHL:
            assert self.bdist_dir is not None
            bdist_dir = Path(self.bdist_dir)
            # Remove extraneneous files in the libtorch wheel
            for file in itertools.chain(
                bdist_dir.rglob("*.a"),
                bdist_dir.rglob("*.so"),
            ):
                if (bdist_dir / file.name).is_file():
                    file.unlink()
            for file in bdist_dir.rglob("*.py"):
                file.unlink()
            # need an __init__.py file otherwise we wouldn't have a package
            (bdist_dir / "torch" / "__init__.py").touch()


class clean(Command):
    user_options: ClassVar[list[tuple[str, str | None, str]]] = []

    def initialize_options(self) -> None:
        pass

    def finalize_options(self) -> None:
        pass

    def run(self) -> None:
        ignores = (CWD / ".gitignore").read_text(encoding="utf-8")
        for wildcard in filter(None, ignores.splitlines()):
            if wildcard.strip().startswith("#"):
                if "BEGIN NOT-CLEAN-FILES" in wildcard:
                    # Marker is found and stop reading .gitignore.
                    break
                # Ignore lines which begin with '#'.
            else:
                # Don't remove absolute paths from the system
                wildcard = wildcard.lstrip("./")
                for filename in glob.iglob(wildcard):
                    try:
                        os.remove(filename)
                    except OSError:
                        shutil.rmtree(filename, ignore_errors=True)


class sailify(Command):
    """Convert CUDA sources to PPU sources with Sailify.

    In-place (default): this tree is rewritten. Out-of-place
    (SAILIFY_OUTPUT_DIR set): the converted tree is written there and this
    tree is left untouched. In neither case is a wheel produced; for
    out-of-place runs run ``bdist_wheel`` in the converted tree afterwards.
    Re-running is safe: an up-to-date tree (checked via the ``.sailify_done``
    marker) is skipped unless SAILIFY_FORCE=1.
    """

    description = "convert CUDA sources to PPU sources with Sailify"
    user_options: ClassVar[list[tuple[str, str | None, str]]] = []

    def initialize_options(self) -> None:
        pass

    def finalize_options(self) -> None:
        pass

    def run(self) -> None:
        if not str2bool(os.getenv("USE_SAIL")):
            raise RuntimeError("The 'sailify' command requires USE_SAIL=1.")
        run_sailify_conversion()


def get_cmake_cache_vars() -> defaultdict[str, CMakeValue]:
    try:
        return defaultdict(lambda: False, cmake.get_cmake_cache_variables())
    except FileNotFoundError:
        # CMakeCache.txt does not exist.
        # Probably running "python setup.py clean" over a clean directory.
        return defaultdict(lambda: False)


def configure_extension_build() -> tuple[
    list[Extension],  # ext_modules
    dict[str, type[Command]],  # cmdclass
    list[str],  # packages
    dict[str, list[str]],  # entry_points
    list[str],  # extra_install_requires
    dict[str, str],  # package_dir
]:
    r"""Configures extension build options according to system environment and user's choice.

    Returns:
      The input to parameters ext_modules, cmdclass, packages, and entry_points as required in setuptools.setup.
    """

    cmake_cache_vars = get_cmake_cache_vars()

    ################################################################################
    # Configure compile flags
    ################################################################################

    library_dirs: list[str] = [str(TORCH_LIB_DIR)]
    extra_install_requires: list[str] = []

    if IS_WINDOWS:
        # /NODEFAULTLIB makes sure we only link to DLL runtime
        # and matches the flags set for protobuf and ONNX
        extra_link_args: list[str] = ["/NODEFAULTLIB:LIBCMT.LIB"]
        # /MD links against DLL runtime
        # and matches the flags set for protobuf and ONNX
        # /EHsc is about standard C++ exception handling
        extra_compile_args: list[str] = ["/MD", "/FS", "/EHsc"]
    else:
        extra_link_args = []
        extra_compile_args = [
            "-Wall",
            "-Wextra",
            "-Wno-strict-overflow",
            "-Wno-unused-parameter",
            "-Wno-missing-field-initializers",
            "-Wno-unknown-pragmas",
            # Python 2.6 requires -fno-strict-aliasing, see
            # http://legacy.python.org/dev/peps/pep-3123/
            # We also depend on it in our code (even Python 3).
            "-fno-strict-aliasing",
        ]

    main_compile_args: list[str] = []
    main_libraries: list[str] = ["torch_python"]

    main_link_args: list[str] = []
    main_sources: list[str] = ["torch/csrc/stub.c"]

    if BUILD_LIBTORCH_WHL:
        main_libraries = ["torch"]
        main_sources = []

    if build_type.is_debug():
        if IS_WINDOWS:
            extra_compile_args += ["/Z7"]
            extra_link_args += ["/DEBUG:FULL"]
        else:
            extra_compile_args += ["-O0", "-g"]
            extra_link_args += ["-O0", "-g"]

    if build_type.is_rel_with_deb_info():
        if IS_WINDOWS:
            extra_compile_args += ["/Z7"]
            extra_link_args += ["/DEBUG:FULL"]
        else:
            extra_compile_args += ["-g"]
            extra_link_args += ["-g"]

    # pypi cuda package that requires installation of cuda runtime, cudnn and cublas
    # should be included in all wheels uploaded to pypi
    pytorch_extra_install_requires = os.getenv("PYTORCH_EXTRA_INSTALL_REQUIREMENTS")
    if pytorch_extra_install_requires:
        report(f"pytorch_extra_install_requirements: {pytorch_extra_install_requires}")
        extra_install_requires.extend(
            map(str.strip, pytorch_extra_install_requires.split("|"))
        )

    # Cross-compile for M1
    if IS_DARWIN:
        macos_target_arch = os.getenv("CMAKE_OSX_ARCHITECTURES", "")
        if macos_target_arch in ["arm64", "x86_64"]:
            macos_sysroot_path = os.getenv("CMAKE_OSX_SYSROOT")
            if macos_sysroot_path is None:
                macos_sysroot_path = (
                    subprocess.check_output(
                        ["xcrun", "--show-sdk-path", "--sdk", "macosx"]
                    )
                    .decode("utf-8")
                    .strip()
                )
            extra_compile_args += [
                "-arch",
                macos_target_arch,
                "-isysroot",
                macos_sysroot_path,
            ]
            extra_link_args += ["-arch", macos_target_arch]

    def make_relative_rpath_args(path: str) -> list[str]:
        if IS_DARWIN:
            return ["-Wl,-rpath,@loader_path/" + path]
        elif IS_WINDOWS:
            return []
        else:
            return ["-Wl,-rpath,$ORIGIN/" + path]

    ################################################################################
    # Declare extensions and package
    ################################################################################

    ext_modules: list[Extension] = []
    # packages that we want to install into site-packages and include them in wheels
    includes = ["torch", "torch.*", "torchgen", "torchgen.*"]
    # exclude folders that they look like Python packages but are not wanted in wheels
    excludes = ["tools", "tools.*", "caffe2", "caffe2.*"]
    if cmake_cache_vars["BUILD_FUNCTORCH"]:
        includes.extend(["functorch", "functorch.*"])
    else:
        excludes.extend(["functorch", "functorch.*"])

    # When USE_SAIL, vendor sailify under torch.sailify (like torch.utils.hipify).
    # Runtime only needs .py files; compat headers are pre-built into torch/include/.ppu_compat/.
    package_dir = {}
    sailify_packages = []
    if str2bool(os.getenv("USE_SAIL")):
        sailify_src = CWD / "third_party" / "sailify"
        includes.extend(["torch.sailify", "torch.sailify.*"])
        # Discover subpackages under sailify source, then prefix with torch.
        _sailify_found = find_packages(
            where=str(sailify_src), include=["sailify", "sailify.*"]
        )
        sailify_packages = ["torch." + p for p in _sailify_found]
        package_dir = {"torch.sailify": str(sailify_src / "sailify")}

    packages = find_packages(include=includes, exclude=excludes)
    packages.extend(sailify_packages)
    C = Extension(
        "torch._C",
        libraries=main_libraries,
        sources=main_sources,
        language="c",
        extra_compile_args=[
            *main_compile_args,
            *extra_compile_args,
        ],
        include_dirs=[],
        library_dirs=library_dirs,
        extra_link_args=[
            *extra_link_args,
            *main_link_args,
            *make_relative_rpath_args("lib"),
        ],
    )
    ext_modules.append(C)

    cmdclass = {
        "bdist_wheel": bdist_wheel,
        "build_ext": build_ext,
        "clean": clean,
        "sailify": sailify,
    }

    entry_points = {
        "console_scripts": [
            "torchrun = torch.distributed.run:main",
        ],
        "torchrun.logs_specs": [
            "default = torch.distributed.elastic.multiprocessing:DefaultLogsSpecs",
        ],
    }

    if cmake_cache_vars["USE_DISTRIBUTED"]:
        # Only enable fr_trace command if distributed is enabled
        entry_points["console_scripts"].append(
            "torchfrtrace = torch.distributed.flight_recorder.fr_trace:main",
        )
    return ext_modules, cmdclass, packages, entry_points, extra_install_requires, package_dir


# post run, warnings, printed at the end to make them more visible
build_update_message = """
It is no longer necessary to use the 'build' or 'rebuild' targets

To install:
  $ python -m pip install --no-build-isolation -v .
To develop locally:
  $ python -m pip install --no-build-isolation -v -e .
To force cmake to re-generate native build files (off by default):
  $ CMAKE_FRESH=1 python -m pip install --no-build-isolation -v -e .
""".strip()


def print_box(msg: str) -> None:
    msg = textwrap.dedent(msg).strip()
    lines = ["", *msg.split("\n"), ""]
    max_width = max(len(l) for l in lines)
    print("+" + "-" * (max_width + 4) + "+", file=sys.stderr, flush=True)
    for line in lines:
        print(f"|  {line:<{max_width}s}  |", file=sys.stderr, flush=True)
    print("+" + "-" * (max_width + 4) + "+", file=sys.stderr, flush=True)


def apply_patch(patch_file: str, target_root: str) -> None:
    import re

    if not os.path.isfile(patch_file):
        raise FileNotFoundError(f"The patch file doesn't exist: {patch_file}")

    command = ["patch", "--batch", "-p1", "-i", patch_file]
    dry_run = subprocess.run(
        [*command, "--dry-run"],
        cwd=target_root,
        capture_output=True,
        text=True,
    )
    # A dry run that succeeds by reversing the patch (returncode 0 with
    # "Assuming -R") must not be applied for real: it would undo an
    # already-applied patch. Check the output first, then the exit code.
    combined_output = (dry_run.stdout or "") + (dry_run.stderr or "")
    if re.search(
        "already exists|Reversed|previously applied",
        combined_output,
        re.IGNORECASE,
    ):
        print("Patch already applied, skipping.")
        return
    if dry_run.returncode != 0:
        print(f"error_output: {combined_output}")
        raise RuntimeError(f"Failed to validate patch before applying: {patch_file}")

    subprocess.run(command, cwd=target_root, check=True)
    print(f"Apply patch: {patch_file}")


def apply_cutlass_sail_patch(patch_file: str, target_root: str) -> None:
    """Apply the CUTLASS SAIL compatibility patch as one logical unit."""
    markers = {
        "include/cutlass/bfloat16.h": (
            "struct numeric_limits<cutlass::bfloat16_t>",
            "namespace platform",
        ),
        "include/cutlass/half.h": (
            "struct numeric_limits<cutlass::half_t>",
            "namespace cutlass {\nnamespace platform {",
        ),
        "include/cutlass/arch/arch.h": ("using Sm80 = PPU0010;",),
        "include/cutlass/epilogue/threadblock/fusion/visitor_2x.hpp": (
            "using Sm80EVT = PPU0010EVT<NodeOp, ChildOps...>;",
        ),
    }
    already_applied = True
    for relative_path, required_markers in markers.items():
        content = Path(target_root, relative_path).read_text(
            encoding="utf-8", errors="replace"
        )
        if not all(marker in content for marker in required_markers):
            already_applied = False
            break
    if already_applied:
        print("CUTLASS SAIL compatibility patch already applied, skipping.")
        return
    apply_patch(patch_file, target_root)


def apply_fa_namespace_patch(namespace_patch: str, fa_root: str) -> None:
    """Install the namespace header required by PyTorch's FlashAttention wrapper."""
    namespace_header = Path(fa_root, "csrc", "flash_attn", "src", "namespace_config.h")
    if namespace_header.is_file() and "FLASH_NAMESPACE_CONFIG_H" in namespace_header.read_text(
        encoding="utf-8", errors="replace"
    ):
        print("flash-attention namespace header already applied, skipping.")
        return
    apply_patch(namespace_patch, fa_root)


def apply_fa_num_splits_patch(num_splits_patch: str, fa_root: str) -> None:
    """Apply the supported FlashAttention num_splits guard idempotently."""
    flash_api = Path(fa_root, "csrc", "flash_attn", "flash_api.cpp")
    if flash_api.is_file() and "num_splits is not supported on PPU" in flash_api.read_text(
        encoding="utf-8", errors="replace"
    ):
        print("flash-attention num_splits guard already applied, skipping.")
        return
    apply_patch(num_splits_patch, fa_root)


def apply_kineto_sail_patch(patch_file: str, kineto_root: str) -> None:
    """Allow SAIL builds to reuse pre-created CUDA::cupti/cudart targets.

    In a T-Head SAIL build container, hg_native.cmake creates CMake imported
    targets ``CUDA::cupti`` and ``CUDA::cudart`` that map to ``libhgpti.so``
    and ``libhggcrt``.  Skip the mandatory ``find_package(CUDAToolkit)`` probe
    when those targets are already present, otherwise configure fails for lack
    of nvcc/CUDA toolkit layout.
    """
    cmake_lists = Path(kineto_root, "libkineto", "CMakeLists.txt")
    if (
        cmake_lists.is_file()
        and "PPU SAIL: skip CUDAToolkit probe" in cmake_lists.read_text(
            encoding="utf-8", errors="replace"
        )
    ):
        print("kineto SAIL CMake patch already applied, skipping.")
        return
    apply_patch(patch_file, kineto_root)


def _missing_submodule_error(torch_root: str, submodule_path: str) -> FileNotFoundError:
    return FileNotFoundError(
        "Required third-party source is missing: "
        f"{os.path.join(torch_root, submodule_path)}\n"
        "Please fetch it with git submodule, for example:\n"
        f"  git submodule update --init --recursive {submodule_path}\n"
        "Or initialize all required submodules with:\n"
        "  git submodule update --init --recursive"
    )


def _cudafy_stamp_path(target_root: str, command: str, version: str) -> str:
    safe_version = version.replace("/", "_")
    return os.path.join(target_root, ".cudafy-for-sail", f"{command}-{safe_version}.stamp")


def _write_cudafy_stamp(target_root: str, command: str, version: str) -> None:
    stamp_path = _cudafy_stamp_path(target_root, command, version)
    os.makedirs(os.path.dirname(stamp_path), exist_ok=True)
    with open(stamp_path, "w") as f:
        f.write(f"command={command}\nversion={version}\n")


def _file_contains(path: str, needle: str) -> bool:
    if not os.path.isfile(path):
        return False
    try:
        with open(path, encoding="utf-8", errors="ignore") as f:
            return needle in f.read()
    except OSError:
        return False


def _tree_contains_any(root: str, markers: tuple[str, ...]) -> bool:
    source_suffixes = (
        ".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp", ".inl",
        ".py", ".txt", ".cmake", ".md",
    )
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in {".git", "build", "dist", "__pycache__"}]
        for filename in filenames:
            if not filename.endswith(source_suffixes):
                continue
            path = os.path.join(dirpath, filename)
            try:
                with open(path, encoding="utf-8", errors="ignore") as f:
                    content = f.read()
            except OSError:
                continue
            if any(marker in content for marker in markers):
                return True
    return False


def _is_cudafy_converted(command: str, version: str, target_root: str) -> bool:
    if os.path.exists(_cudafy_stamp_path(target_root, command, version)):
        return True

    if command == "flash-attention":
        return not _tree_contains_any(
            target_root,
            (
                "hggc", "HGGC", "HGTX", "__HGGCCC__",
                "PPU_", "PPU_CP_ASYNC", "CUTE_ARCH_CP_ASYNC_PPU_ENABLED",
            ),
        )

    if command == "actlize":
        return (
            os.path.exists(os.path.join(target_root, "cute", "hggc_arch_compat.h"))
            and _file_contains(
                os.path.join(target_root, "cutlass", "arch", "mma_sm80.h"),
                "File name compatibility shim",
            )
        )

    return False


def run_cudafy_once(
    torch_root: str,
    command: str,
    version: str,
    target_root: str,
) -> None:
    cudafy_script = os.path.join(
        torch_root, "third_party", "cudafy-for-sail", "cudafy.py"
    )
    if not os.path.isfile(cudafy_script):
        raise _missing_submodule_error(torch_root, "third_party/cudafy-for-sail")
    if not os.path.isdir(target_root):
        target_arg = os.path.relpath(target_root, torch_root)
        raise _missing_submodule_error(torch_root, target_arg)

    if _is_cudafy_converted(command, version, target_root):
        print(f"Skip cudafy {command} {version}: already converted.")
        return

    target_arg = os.path.relpath(target_root, torch_root)
    cudafy_arg = os.path.relpath(cudafy_script, torch_root)
    cli_version = (
        version[1:] if command == "actlize" and version.startswith("v") else version
    )
    cmd = ["python3", cudafy_arg, command, f"--version={cli_version}", target_arg]
    print(f"Run cudafy: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=torch_root, check=True)
    _write_cudafy_stamp(target_root, command, version)


def check_path_exists(path: str) -> None:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"The path doesn't exist: '{path}', please check PPU_SDK environment."
        )


def Init_ppu_build_env() -> None:
    # SAIL uses native PCCL. Allow callers to override its locations, but use
    # the SDK's include/lib entry points when they are not explicitly configured.
    # CUDA-compatible mode continues to require externally supplied NCCL paths.
    use_sail = str2bool(os.getenv("USE_SAIL"))
    if use_sail:
        include_var = "PCCL_INCLUDE_DIR"
        lib_var = "PCCL_LIB_DIR"
        library_name = "PCCL"
        ppu_sdk = os.environ.get("PPU_SDK", "/usr/local/PPU_SDK")
        sdk_include = os.path.join(ppu_sdk, "include")
        sdk_lib = os.path.join(ppu_sdk, "lib")
        if not (
            os.path.isfile(os.path.join(sdk_include, "pccl.h"))
            and os.path.isfile(os.path.join(sdk_lib, "libpccl.so"))
        ):
            sdk_include = os.path.join(ppu_sdk, "targets", "x86_64-linux", "include")
            sdk_lib = os.path.join(ppu_sdk, "targets", "x86_64-linux", "lib")
        ppu_comm_include = os.environ.get(include_var) or sdk_include
        ppu_comm_lib = os.environ.get(lib_var) or sdk_lib
        os.environ[include_var] = ppu_comm_include
        os.environ[lib_var] = ppu_comm_lib
    else:
        include_var = "NCCL_INCLUDE_DIR"
        lib_var = "NCCL_LIB_DIR"
        library_name = "NCCL"
        ppu_comm_include = os.getenv(include_var)
        ppu_comm_lib = os.getenv(lib_var)
    missing_comm_vars = [
        name
        for name, value in ((include_var, ppu_comm_include), (lib_var, ppu_comm_lib))
        if not value
    ]
    if missing_comm_vars:
        raise RuntimeError(
            f"{library_name} paths must be configured before building. Set "
            + ", ".join(missing_comm_vars)
            + "."
        )

    check_path_exists(ppu_comm_include)
    check_path_exists(ppu_comm_lib)
    print(f"Using {include_var}: {ppu_comm_include}")
    print(f"Using {lib_var}: {ppu_comm_lib}")
    if use_sail:
        print("PPU build mode: SAIL (USE_SAIL=1), using native PCCL")

    # enable building flash attention for scaled dot product attention
    if os.getenv("USE_FLASH_ATTENTION") is None:
        os.environ["USE_FLASH_ATTENTION"] = "True"

    # enable building memory efficient attention for scaled dot product attention
    if os.getenv("USE_MEM_EFF_ATTENTION") is None:
        os.environ["USE_MEM_EFF_ATTENTION"] = "True"

    # SAIL uses native PPU architecture names; cudafy keeps CUDA compute
    # capabilities for the compatibility compiler.
    if use_sail:
        if os.getenv("TORCH_CUDA_ARCH_LIST"):
            raise RuntimeError(
                "SAIL builds do not support TORCH_CUDA_ARCH_LIST. "
                "Unset it and set PYTORCH_SAIL_ARCH to ppu_10, ppu_15, "
                "or a semicolon-separated list of both."
            )
        sail_arch = os.getenv("PYTORCH_SAIL_ARCH")
        if not sail_arch:
            sail_arch = "ppu_10;ppu_15"
            os.environ["PYTORCH_SAIL_ARCH"] = sail_arch
            print("PYTORCH_SAIL_ARCH is not set; defaulting to ppu_10;ppu_15")
        sail_arches = [
            arch for arch in sail_arch.replace(" ", ";").split(";") if arch
        ]
        unsupported_arches = sorted(set(sail_arches) - {"ppu_10", "ppu_15"})
        if not sail_arches or unsupported_arches:
            invalid = ", ".join(unsupported_arches) or "empty value"
            raise RuntimeError(
                f"Unsupported PYTORCH_SAIL_ARCH value(s): {invalid}. "
                "Supported values are ppu_10 and ppu_15."
            )
    elif os.getenv("TORCH_CUDA_ARCH_LIST") is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "8.0"

    if use_sail:
        # SAIL always uses the native PCCL route; CMake applies the same rule.
        os.environ["USE_PCCL"] = "1"
    else:
        # CUDA-compatible builds retain the upstream NCCL configuration interface.
        if os.getenv("USE_NCCL") is None:
            os.environ["USE_NCCL"] = "True"
        if os.getenv("USE_SYSTEM_NCCL") is None:
            os.environ["USE_SYSTEM_NCCL"] = "1"

    if os.getenv("BUILD_TEST") is None:
        os.environ["BUILD_TEST"] = "False"

    print("Init ppu build env done ...")


# Written into a converted tree so that re-running setup.py there builds
# instead of trying to convert an already-converted tree.
SAILIFY_MARKER = ".sailify_done"

# Extensions sailify rewrites (mirrors its DEFAULT_EXTENSIONS) and directories
# that cannot change the result but would dominate the walk.
_SAILIFY_EXTS = (".cu", ".cuh", ".c", ".cc", ".cpp", ".h", ".hpp", ".inl")
_SAILIFY_FINGERPRINT_EXTS = _SAILIFY_EXTS + (
    ".py",
    ".cmake",
    ".txt",
    ".json",
    ".patch",
    ".in",
)
_SAILIFY_SKIP_DIRS = {".git", "build", "dist", "__pycache__", ".ppu_compat"}


def _sailify_fingerprint() -> str:
    """Return a stable metadata fingerprint for all convertible sources."""
    import hashlib

    digest = hashlib.sha256()
    count = 0
    for dirpath, dirnames, filenames in os.walk(CWD):
        dirnames[:] = sorted(
            d for d in dirnames if d not in _SAILIFY_SKIP_DIRS
        )
        for name in sorted(filenames):
            if not name.endswith(_SAILIFY_FINGERPRINT_EXTS):
                continue
            path = os.path.join(dirpath, name)
            try:
                stat = os.lstat(path)
            except OSError:
                continue
            relative_path = os.path.relpath(path, CWD)
            digest.update(relative_path.encode("utf-8", errors="surrogateescape"))
            digest.update(f"\0{stat.st_size}\0{stat.st_mtime_ns}\n".encode())
            count += 1
    return f"sources={count} metadata_sha256={digest.hexdigest()}"


# PPU_SDK 2.3 moved cub/thrust under sail::.
_PPU_SDK_2_3 = 20300


def _sailify_extra_mappings(sdk_version) -> str:
    """Extra-mapping file for sailify.

    The PPU_SDK >= 2.3 renames (cub under ``sail::`` behind the wrapped
    namespace) must not run on older SDKs, so they live in their own file and
    are prepended only from 2.3 on.
    """
    base = CWD / "third_party" / "sailify_torch_extra_mappings.json"
    from sailify.ppu_sdk_version import version_to_int

    if not (sdk_version and version_to_int(sdk_version) >= _PPU_SDK_2_3):
        return str(base)
    sdk23 = CWD / "third_party" / "sailify_torch_extra_mappings_sdk23.json"
    mappings = json.loads(sdk23.read_text()) + json.loads(base.read_text())
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
        json.dump(mappings, fh)
    atexit.register(Path(fh.name).unlink, missing_ok=True)
    return fh.name


def _sailify_sdk_version():
    sailify_src = CWD / "third_party" / "sailify"
    if not sailify_src.is_dir():
        raise FileNotFoundError(
            f"sailify source not found at {sailify_src}. "
            "Ensure the submodule is checked out."
        )
    # Make sailify importable without `pip install -e`
    if str(sailify_src) not in sys.path:
        sys.path.insert(0, str(sailify_src))
    from sailify.ppu_sdk_version import detect_ppu_sdk_version

    return detect_ppu_sdk_version()


def run_sailify_conversion() -> bool:
    """Convert this tree's CUDA sources to PPU. Returns True when the conversion
    was in place (so the caller should keep building this tree), False when it
    went to a separate output tree (so the caller should stop -- the build has
    to run over there).

    Two modes:

    * In-place (default). sailify() with an empty output_directory falls
      back to output_directory = project_directory and rewrites every
      .cu/.cuh/.c/.cc/.cpp/.h/.hpp/.inl under the tree -- including third_party,
      which is not in its SKIP_DIRS. The build continues on this tree in the
      same invocation. This is only safe on a throwaway checkout (CI) where
      there is no committable tree or pristine submodule to protect; on a dev
      tree set SAILIFY_OUTPUT_DIR to convert out of place instead.

    * Out-of-place (SAILIFY_OUTPUT_DIR set). The result is written elsewhere
      and this tree is left untouched, staying upstream CUDA code plus our
      PPU patches with the cutlass/gloo submodules pristine. Because the
      result lands elsewhere, this tree is still CUDA code afterwards and
      cannot be built; the caller stops.

    Re-running is safe and cheap. sailify's _copytree_compat() overwrites the
    output tree file by file (swallowing errors), so converting again would
    silently discard edits made there while debugging. A fingerprint of the
    sources is recorded in the target tree and the conversion is skipped while
    it still matches; SAILIFY_FORCE=1 converts regardless.
    """
    out_dir_env = os.getenv("SAILIFY_OUTPUT_DIR")
    explicit_in_place = str2bool(os.getenv("SAILIFY_IN_PLACE"))
    if explicit_in_place and out_dir_env:
        raise RuntimeError(
            "SAILIFY_IN_PLACE and SAILIFY_OUTPUT_DIR are mutually exclusive; "
            "unset one of them."
        )
    # In-place is the default: without SAILIFY_OUTPUT_DIR this tree is
    # rewritten and the build continues on it. SAILIFY_IN_PLACE=1 is accepted
    # as an explicit declaration of the default behavior.
    in_place = explicit_in_place or not out_dir_env
    if in_place:
        out_dir = os.path.abspath(CWD)
    else:
        out_dir = os.path.abspath(out_dir_env)
        if out_dir == os.path.abspath(CWD):
            raise RuntimeError(
                f"SAILIFY_OUTPUT_DIR must differ from the source tree ({CWD}); "
                "unset it to rewrite this tree in place instead."
            )

    marker = Path(out_dir, SAILIFY_MARKER)
    fingerprint = _sailify_fingerprint()
    sdk_version = _sailify_sdk_version()
    forced = str2bool(os.getenv("SAILIFY_FORCE"))
    if marker.is_file() and not forced:
        previous = marker.read_text(encoding="utf-8")
        # The conversion depends on the PPU SDK as well as on the sources.
        if (
            f"fingerprint: {fingerprint}\n" in previous
            and f"ppu_sdk_version: {sdk_version}\n" in previous
        ):
            print(
                f"sailify: {out_dir} is already up to date ({fingerprint}); "
                "skipping conversion. Use SAILIFY_FORCE=1 to convert anyway."
            )
            if not in_place:
                _print_sailify_handover(out_dir)
            return in_place
        print("sailify: sources changed since the last conversion, re-converting.")
        print(f"  recorded: {previous.strip()}")
        print(f"  current : fingerprint: {fingerprint}")
        print(f"  current : ppu_sdk_version: {sdk_version}")
        print(
            "  NOTE: this overwrites source files in the target tree; any edits "
            "made there will be lost."
        )

    sailify_src = CWD / "third_party" / "sailify"
    if not sailify_src.is_dir():
        raise FileNotFoundError(
            f"sailify source not found at {sailify_src}. "
            "Ensure the submodule is checked out."
        )
    # Make sailify importable without `pip install -e`
    if str(sailify_src) not in sys.path:
        sys.path.insert(0, str(sailify_src))
    from sailify.sailify_python import sailify

    extra_mapping = _sailify_extra_mappings(sdk_version)
    # These CUTLASS files are intentionally handled by the SAIL patch below.
    # Converting them as well would move std::numeric_limits into
    # cutlass::platform and then add the same specialization a second time.
    ignores = [
        "**/third_party/cutlass/include/cutlass/bfloat16.h",
        "**/third_party/cutlass/include/cutlass/half.h",
        "**/third_party/cutlass/include/cutlass/arch/arch.h",
        "**/third_party/cutlass/include/cutlass/epilogue/threadblock/fusion/visitor_2x.hpp",
        *(
            pattern
            for pattern in os.getenv("SAILIFY_IGNORES", "").split(os.pathsep)
            if pattern
        ),
    ]
    print(f"=== sailify: {CWD} -> {'(in place)' if in_place else out_dir} ===")
    # Drop a stale marker first: if the conversion dies halfway the tree is
    # inconsistent, and no marker means the next run redoes it instead of
    # trusting a half-converted tree.
    if marker.is_file():
        marker.unlink()
    results = sailify(
        project_directory=str(CWD),
        # Empty output_directory makes sailify convert in place; a distinct dir
        # makes it copy first, then convert.
        output_directory="" if in_place else out_dir,
        extra_mapping=extra_mapping,
        ignores=ignores,
        inject_compat_include=str2bool(os.getenv("SAILIFY_INJECT_COMPAT_INCLUDE", "1")),
        inject_compat_include_ignores=[
            "torch/csrc/inductor/aoti_torch/generated/**",
        ],
        verbose=True,
    )
    n_ok = sum(1 for r in results.values() if r.status == "ok")
    n_skip = sum(1 for r in results.values() if r.status == "skipped")
    failures = {
        path: result.status
        for path, result in results.items()
        if result.status not in {"ok", "skipped"}
    }
    print(f"sailify: {n_ok} files converted, {n_skip} files skipped.")
    if failures:
        details = "\n".join(
            f"  {path}: {status}" for path, status in list(failures.items())[:20]
        )
        raise RuntimeError(
            f"sailify failed to convert {len(failures)} file(s):\n{details}"
        )

    # Written only on success, so an interrupted run leaves no marker.
    marker.write_text(
        f"source: {CWD}\nin_place: {in_place}\nfingerprint: {fingerprint}\n"
        f"ppu_sdk_version: {sdk_version}\n",
        encoding="utf-8",
    )
    if not in_place:
        _print_sailify_handover(out_dir)
    return in_place


def _ensure_sailify_command() -> None:
    """Make a `sailify` executable visible to the CMake run.

    gloo's cmake/Sailify.cmake does
        find_program(SAILIFY_COMMAND sailify)
    at configure time to convert its own device sources -- that is what produces
    gloo_hg -- and that command exists only once sailify's console_scripts entry
    point has been installed. The PPU SDK does not ship it, despite what gloo's
    "Ensure the PPU SDK environment is sourced" message suggests, so on a clean
    checkout there is nothing to find and configure fails outright.

    Rather than pip-installing mid-build, which would mutate the environment for
    everything downstream, write a wrapper that runs the module straight out of
    third_party/sailify and prepend it to PATH. CMake subprocesses inherit
    os.environ, so find_program resolves it, and nothing outside this build is
    touched. If no writable+executable location can be found, this raises with
    the pip command to run by hand.

    Gated on the checkout rather than on USE_SAIL: gloo includes Sailify.cmake
    whenever its USE_PPU is on, which it inherits from torch's option(USE_PPU
    ON) -- so a build that never set USE_SAIL can still need this.
    """
    if shutil.which("sailify"):
        return  # already installed (e.g. pip install -e); leave it alone

    sailify_src = CWD / "third_party" / "sailify"
    if not (sailify_src / "sailify_cli.py").is_file():
        # No sailify checkout at all: either not a PPU build or the submodule is
        # missing. Say nothing and let CMake report it if it actually matters.
        return

    body = (
        "#!/bin/sh\n"
        # ${PYTHONPATH:+:$PYTHONPATH} keeps an unset PYTHONPATH from turning
        # into ":<path>", whose leading empty entry Python reads as the cwd.
        f'PYTHONPATH="{sailify_src}${{PYTHONPATH:+:$PYTHONPATH}}"\n'
        "export PYTHONPATH\n"
        f'exec "{sys.executable}" -m sailify_cli "$@"\n'
    )

    # Check importability before bothering with a wrapper. sailify uses 3.9+
    # builtin-generic subscripts, so on an older interpreter `import sailify`
    # fails outright -- and `sailify --help` would not catch it, because those
    # imports happen lazily inside the CLI. A version mismatch is also not
    # something a different wrapper location would fix, so it belongs here
    # rather than inside the fallback loop below.
    try:
        subprocess.check_output(
            [sys.executable, "-c", "import sailify"],
            env=dict(os.environ, PYTHONPATH=str(sailify_src)),
            stderr=subprocess.STDOUT,
        )
    except subprocess.CalledProcessError as e:
        raise RuntimeError(
            f"sailify cannot be imported by {sys.executable}, which gloo's "
            f"cmake/Sailify.cmake needs at configure time:\n"
            f"{e.output.decode(errors='replace')}"
        ) from e

    # build/ is the natural home, but it is not always writable -- a tree built
    # once as root leaves it owned by root. Fall back to a temp dir, then check
    # the wrapper actually runs: /tmp is sometimes mounted noexec, and that
    # would otherwise surface much later as an unexplained CMake failure.
    for candidate in (CWD / "build" / "sailify_bin", None):
        try:
            if candidate is None:
                bin_dir = Path(tempfile.mkdtemp(prefix="torch_sailify_bin_"))
            else:
                candidate.mkdir(parents=True, exist_ok=True)
                bin_dir = candidate
            wrapper = bin_dir / "sailify"
            wrapper.write_text(body, encoding="utf-8")
            wrapper.chmod(0o755)
            subprocess.check_output(
                [str(wrapper), "--help"], stderr=subprocess.STDOUT
            )
        except (OSError, subprocess.CalledProcessError) as e:
            report(f"-- sailify wrapper in {candidate or 'a temp dir'} unusable: {e}")
            continue
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        report(f"-- sailify not on PATH; generated wrapper at {wrapper}")
        return

    raise RuntimeError(
        "Could not place a runnable `sailify` wrapper, which gloo's "
        "cmake/Sailify.cmake needs at configure time. Install it manually:\n"
        f"    pip install -e {sailify_src} --no-deps"
    )


def _print_sailify_handover(out_dir: str) -> None:
    print(
        "\n"
        "=========================================================\n"
        "This tree was NOT modified and is still CUDA code, so the\n"
        "build has to run in the converted tree:\n"
        f"    cd {out_dir}\n"
        "    python3 setup.py bdist_wheel\n"
        "========================================================="
    )

def main() -> None:
    if BUILD_LIBTORCH_WHL and BUILD_PYTHON_ONLY:
        raise RuntimeError(
            "Conflict: 'BUILD_LIBTORCH_WHL' and 'BUILD_PYTHON_ONLY' can't both be 1. "
            "Set one to 0 and rerun."
        )

    use_sail = str2bool(os.getenv("USE_SAIL"))
    if use_sail and not (CWD / SAILIFY_MARKER).exists():
        converted_in_place = run_sailify_conversion()
        if not converted_in_place:
            sys.exit(0)

    on_ppu = os.environ.get("PPU_SDK")
    if on_ppu:
        Init_ppu_build_env()
        torch_root = os.path.dirname(os.path.abspath(__file__))
        patch_root = os.path.join(torch_root, "third_party")
        cutlass_root = os.path.join(patch_root, "cutlass")
        cutlass_include_root = os.path.join(cutlass_root, "include")
        if not os.path.exists(cutlass_root):
            raise _missing_submodule_error(torch_root, "third_party/cutlass")

        # cutlass is required independently of flash-attention.
        if use_sail:
            cutlass_patch_file = os.path.join(
                patch_root,
                "cutlass_platform_numeric_limits_and_arch_aliases.patch",
            )
            apply_cutlass_sail_patch(cutlass_patch_file, cutlass_root)
        else:
            # SAIL-only branch: the CUDA-compatible conversion path is disabled.
            raise RuntimeError(
                "CUDA-compatible builds are disabled on this SAIL-only "
                "branch. Set USE_SAIL=1 to build."
            )
            # cudafy_root = os.path.join(patch_root, "cudafy-for-sail")
            # if not os.path.exists(cudafy_root):
            #     raise _missing_submodule_error(
            #         torch_root, "third_party/cudafy-for-sail"
            #     )
            # run_cudafy_once(
            #     torch_root,
            #     "flash-attention",
            #     "2.7.2",
            #     fa_root,
            # )
            # run_cudafy_once(
            #     torch_root,
            #     "actlize",
            #     "v0.8.0",
            #     cutlass_include_root,
            # )
            # if str2bool(os.environ.get("USE_MEM_EFF_ATTENTION")):
            #     xformers_root = os.path.join(patch_root, "xformers")
            #     xformers_actlize_include = os.path.join(
            #         xformers_root, "third_party", "actlize", "include"
            #     )
            #     if not os.path.isdir(xformers_root):
            #         raise _missing_submodule_error(torch_root, "third_party/xformers")
            #     if not os.path.isdir(xformers_actlize_include):
            #         raise _missing_submodule_error(
            #             torch_root, "third_party/xformers/third_party/actlize"
            #         )
            #     run_cudafy_once(
            #         torch_root,
            #         "xformers",
            #         "0.0.27",
            #         xformers_root,
            #     )
            #     run_cudafy_once(
            #         torch_root,
            #         "actlize",
            #         "0.5.0",
            #         xformers_actlize_include,
            #     )
            # cutlass_patch_file = os.path.join(
            #     patch_root, "cutlass_platform_numeric_limits.patch"
            # )
        use_fa = os.environ.get("USE_FLASH_ATTENTION")
        if use_fa in ["True", "1", "TRUE"]:
            fa_root = os.path.join(patch_root, "flash-attention")
            if not os.path.exists(fa_root):
                raise _missing_submodule_error(torch_root, "third_party/flash-attention")

            fa_namespace_patch = os.path.join(
                patch_root, "flash_attention_namespace_config.patch"
            )
            fa_num_splits_patch = os.path.join(
                patch_root, "flash_attention_num_splits_guard.patch"
            )
            apply_fa_namespace_patch(fa_namespace_patch, fa_root)
            apply_fa_num_splits_patch(fa_num_splits_patch, fa_root)

        kineto_root = os.path.join(patch_root, "kineto")
        if os.path.exists(kineto_root):
            kineto_patch_file = os.path.join(
                patch_root, "kineto_libkineto_cmake_sail.patch"
            )
            apply_kineto_sail_patch(kineto_patch_file, kineto_root)

        # SAIL-only branch: the cudafy (CUDA-compatible) patch path is disabled.
        # else:
        #     apply_patch(cutlass_patch_file, cutlass_root)

    install_requires = [
        "filelock",
        "typing-extensions>=4.10.0",
        'setuptools ; python_version >= "3.12"',
        "sympy>=1.13.3",
        "networkx>=2.5.1",
        "jinja2",
        "fsspec>=0.8.5",
    ]
    if BUILD_PYTHON_ONLY:
        install_requires += [f"{LIBTORCH_PKG_NAME}=={TORCH_VERSION}"]

    # Parse the command line and check the arguments before we proceed with
    # building deps and setup. We need to set values so `--help` works.
    dist = Distribution()
    dist.script_name = os.path.basename(sys.argv[0])
    dist.script_args = sys.argv[1:]
    try:
        dist.parse_command_line()
    except setuptools.errors.BaseError as e:
        print(e, file=sys.stderr)
        sys.exit(1)


    mirror_files_into_torchgen()
    if RUN_BUILD_DEPS:
        build_deps()
        mirror_inductor_external_kernels()

    (
        ext_modules,
        cmdclass,
        packages,
        entry_points,
        extra_install_requires,
        package_dir,
    ) = configure_extension_build()
    install_requires += extra_install_requires

    torch_package_data = [
        "py.typed",
        "bin/*",
        "test/*",
        "*.pyi",
        "**/*.pyi",
        "lib/*.pdb",
        "lib/**/*.pdb",
        "lib/*shm*",
        "lib/torch_shm_manager",
        "lib/*.h",
        "lib/**/*.h",
        "include/*.h",
        "include/**/*.h",
        "include/*.hpp",
        "include/**/*.hpp",
        "include/*.cuh",
        "include/**/*.cuh",
        "csrc/inductor/aoti_runtime/model.h",
        "_inductor/codegen/*.h",
        "_inductor/codegen/aoti_runtime/*.h",
        "_inductor/codegen/aoti_runtime/*.cpp",
        "_inductor/script.ld",
        "_inductor/kernel/flex/templates/*.jinja",
        "_inductor/kernel/templates/*.jinja",
        "_export/serde/*.yaml",
        "_export/serde/*.thrift",
        "share/cmake/ATen/*.cmake",
        "share/cmake/Caffe2/*.cmake",
        "share/cmake/Caffe2/public/*.cmake",
        # SAIL only: the HG language modules that public/hg_native.cmake needs
        # in order to enable_language(HG) from an installed tree. CMake installs
        # them (see the USE_SAIL install rules in CMakeLists.txt), but this
        # allow-list decides what actually lands in the wheel, and its globs are
        # not recursive -- hence one entry per level, plus .cmake.in for the
        # compiler-info template. On non-SAIL builds these simply match nothing.
        "share/cmake/Caffe2/cmake-hgcc/Modules/*.cmake",
        "share/cmake/Caffe2/cmake-hgcc/Modules/*.cmake.in",
        "share/cmake/Caffe2/cmake-hgcc/Modules/Compiler/*.cmake",
        "share/cmake/Caffe2/Modules_CUDA_fix/*.cmake",
        "share/cmake/Caffe2/Modules_CUDA_fix/upstream/*.cmake",
        "share/cmake/Caffe2/Modules_CUDA_fix/upstream/FindCUDA/*.cmake",
        "share/cmake/Gloo/*.cmake",
        "share/cmake/Tensorpipe/*.cmake",
        "share/cmake/Torch/*.cmake",
        "utils/benchmark/utils/*.cpp",
        "utils/benchmark/utils/valgrind_wrapper/*.cpp",
        "utils/benchmark/utils/valgrind_wrapper/*.h",
        "utils/model_dump/skeleton.html",
        "utils/model_dump/code.js",
        "utils/model_dump/*.mjs",
        "_dynamo/graph_break_registry.json",
        "tools/dynamo/gb_id_mapping.py",
    ]

    if not BUILD_LIBTORCH_WHL:
        torch_package_data += [
            "lib/libtorch_python.so",
            "lib/libtorch_python.dylib",
            "lib/libtorch_python.dll",
        ]
    if not BUILD_PYTHON_ONLY:
        torch_package_data += [
            "lib/*.so*",
            "lib/*.dylib*",
            "lib/*.dll",
            "lib/*.lib",
        ]
        # XXX: Why not use wildcards ["lib/aotriton.images/*", "lib/aotriton.images/**/*"] here?
        aotriton_image_path = TORCH_DIR / "lib" / "aotriton.images"
        aks2_files = [
            file.relative_to(TORCH_DIR).as_posix()
            for file in aotriton_image_path.rglob("*")
            if file.is_file()
        ]
        torch_package_data += aks2_files
    if get_cmake_cache_vars()["USE_TENSORPIPE"]:
        torch_package_data += [
            "include/tensorpipe/*.h",
            "include/tensorpipe/**/*.h",
        ]
    if get_cmake_cache_vars()["USE_KINETO"]:
        torch_package_data += [
            "include/kineto/*.h",
            "include/kineto/**/*.h",
        ]
    torchgen_package_data = [
        "packaged/*",
        "packaged/**/*",
    ]
    package_data = {
        "torch": torch_package_data,
    }
    # some win libraries are excluded
    # these are statically linked
    exclude_windows_libs = [
        "lib/dnnl.lib",
        "lib/kineto.lib",
        "lib/libprotobuf-lite.lib",
        "lib/libprotobuf.lib",
        "lib/libprotoc.lib",
    ]
    exclude_package_data = {
        "torch": exclude_windows_libs,
    }
    if str2bool(os.getenv("USE_SAIL")):
        torch_package_data += [
            "include/.ppu_compat/*.h",
        ]
        # Compat templates/headers for JIT-time .ppu_compat generation.
        package_data["torch.sailify"] = [
            "compatible_wrapper.h.tpl",
            "*.h",
            "unsupported_stubs/*.json",
        ]

    if not BUILD_LIBTORCH_WHL:
        package_data["torchgen"] = torchgen_package_data
        exclude_package_data["torchgen"] = ["*.py[co]"]
    else:
        # no extensions in BUILD_LIBTORCH_WHL mode
        ext_modules = []

    setup(
        name=TORCH_PACKAGE_NAME,
        version=TORCH_VERSION,
        ext_modules=ext_modules,
        cmdclass=cmdclass,
        packages=packages,
        package_dir=package_dir,
        entry_points=entry_points,
        install_requires=install_requires,
        package_data=package_data,
        exclude_package_data=exclude_package_data,
        # Disable automatic inclusion of data files because we want to
        # explicitly control with `package_data` above.
        include_package_data=False,
    )
    if EMIT_BUILD_WARNING:
        print_box(build_update_message)


if __name__ == "__main__":
    main()
