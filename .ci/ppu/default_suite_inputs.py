"""Package and verify the artifacts shared by the Zhenwu CI shards."""

import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import zipfile
from io import BytesIO
from pathlib import Path


TIMINGS = tuple(
    f".additional_ci_files/{name}.json" for name in ("test-times", "test-class-times")
)
# aten/tools/run_tests.sh distinguishes required test binaries from feature-gated ones.
ATEN = (
    "basic atest scalar_test broadcast_test wrapdim_test apply_utils_test "
    "dlconvertor_test native_test scalar_tensor_test undefined_tensor_test "
    "extension_backend_test lazy_tensor_test tensor_iterator_test Dict_test "
    "cpu_generator_test legacy_vmap_test operators_test"
).split()
ATEN_OPTIONAL = (
    "tensor_interop_test cudnn_test cuda_generator_test apply_test stream_test "
    "cuda_half_test cuda_vectorized_test cuda_distributions_test cuda_optional_test "
    "cuda_tensor_interop_test cuda_complex_test cuda_complex_math_test cuda_cub_test "
    "cuda_atomic_ops_test cuda_allocator_test cuda_event_test"
).split()
TORCH_BIN = (
    "test_api test_jit test_lazy test_mobile_nnc aot_model_compiler_test "
    "test_privateuse1_profiler test_profiler_collection test_global_state_manager"
).split()
CUSTOM = (
    "custom-op-build/libcustom_ops.so",
    "custom-op-build/test_custom_ops",
    "custom-backend-build/libcustom_backend.so",
    "custom-backend-build/test_custom_backend",
    "jit-hook-build/test_jit_hooks",
)
REQUIRED_WHEEL = {f"torch/bin/{name}" for name in TORCH_BIN} | {
    "torch/bin/test_interpreter_async.pt",
    "torch/bin/script_module_v4.ptl",
    "torch/lib/libbackend_with_compiler.so",
    "torch/lib/libjitbackend_test.so",
    "torch/lib/libtorchbind_test.so",
}
DISTRIBUTED_WHEEL = {
    f"torch/bin/{name}"
    for name in (
        "FileStoreTest", "HashStoreTest", "TCPStoreTest", "ProcessGroupGlooTest",
        "ProcessGroupNCCLTest", "ProcessGroupNCCLErrorsTest", "test_cpp_rpc",
    )
}
REQUIRED = (
    set(TIMINGS)
    | {f"build/bin/{name}" for name in ATEN}
    | {f"build/custom_test_artifacts/{name}" for name in CUSTOM}
)
OPTIONAL = {f"build/bin/{name}" for name in ATEN_OPTIONAL}
ALLOWED = REQUIRED | OPTIONAL
ARCHIVE = "test-inputs.tar.gz"


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def wheel_in(wheel_dir):
    wheels = list(wheel_dir.glob("torch-*.whl"))
    if len(wheels) != 1 or not wheels[0].is_file() or wheels[0].is_symlink():
        raise ValueError("expected exactly one regular torch wheel")
    wheel = wheels[0]
    with zipfile.ZipFile(wheel) as archive:
        files = {info.filename for info in archive.infolist() if info.file_size}
    required = REQUIRED_WHEEL
    if os.getenv("BUILD_DISTRIBUTED_SUITE") == "true" or os.getenv("TEST_CONFIG") == "distributed":
        required = required | DISTRIBUTED_WHEEL
    if missing := required - files:
        raise ValueError(f"missing wheel inputs: {', '.join(sorted(missing))}")
    return wheel


def validate_timing(handle, name):
    default = json.load(handle).get("default", {}).get("default")
    if not isinstance(default, dict) or not default:
        raise ValueError(f"missing community timing data in {name}")


def pack(sha, wheel, suite_dir):
    suite_dir.mkdir(parents=True, exist_ok=True)
    files = REQUIRED | {name for name in OPTIONAL if Path(name).is_file()}
    with tarfile.open(suite_dir / ARCHIVE, "w:gz", compresslevel=3) as bundle:
        for name in sorted(files):
            path = Path(name)
            if not path.is_file() or not path.stat().st_size:
                raise ValueError(f"missing or empty build input: {name}")
            if name in TIMINGS:
                with path.open() as handle:
                    validate_timing(handle, name)
            elif not name.endswith(".so") and not (path.stat().st_mode & 0o111):
                raise ValueError(f"native test is not executable: {name}")
            with path.open("rb") as handle:
                entry = tarfile.TarInfo(name)
                entry.size = path.stat().st_size
                entry.mode = 0o644 if name in TIMINGS or name.endswith(".so") else 0o755
                bundle.addfile(entry, handle)
    manifest = {
        "schema": 1,
        "source_sha": sha,
        "wheel": wheel.name,
        "wheel_sha256": digest(wheel),
        "test_inputs_sha256": digest(suite_dir / ARCHIVE),
    }
    (suite_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def verify(sha, wheel, suite_dir, destination=None):
    manifest = json.loads((suite_dir / "manifest.json").read_text())
    if manifest["schema"] != 1 or manifest["source_sha"] != sha:
        raise ValueError("manifest version or source SHA mismatch")
    if manifest["wheel"] != wheel.name or manifest["wheel_sha256"] != digest(wheel):
        raise ValueError("torch wheel name or SHA-256 mismatch")
    archive = suite_dir / ARCHIVE
    if manifest["test_inputs_sha256"] != digest(archive):
        raise ValueError("test input bundle SHA-256 mismatch")
    seen = set()
    with tarfile.open(archive, "r|gz") as bundle:
        for entry in bundle:
            name = entry.name
            if name not in ALLOWED or name in seen or not entry.isreg():
                raise ValueError("unexpected test input bundle entry")
            executable = name.startswith("build/") and not name.endswith(".so")
            if not entry.size or (executable and not entry.mode & 0o111):
                raise ValueError(f"empty or non-executable test input: {name}")
            seen.add(name)
            if name in TIMINGS or destination is not None:
                with bundle.extractfile(entry) as source:
                    if name in TIMINGS:
                        source = BytesIO(source.read())
                        validate_timing(source, name)
                        source.seek(0)
                    if destination is not None:
                        target = destination / name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        with target.open("xb") as handle:
                            shutil.copyfileobj(source, handle)
                        target.chmod(0o755 if executable else 0o644)
    if REQUIRED - seen:
        raise ValueError(f"missing test inputs: {', '.join(sorted(REQUIRED - seen))}")
    return manifest["wheel_sha256"]


def main():
    mode, sha, wheel_dir, suite_dir, *args = sys.argv[1:]
    try:
        if not re.fullmatch(r"[0-9a-f]{40}", sha):
            raise ValueError("expected a full source SHA")
        wheel = wheel_in(Path(wheel_dir))
        if mode == "build" and not args:
            pack(sha, wheel, Path(suite_dir))
        elif mode == "verify" and not args:
            verify(sha, wheel, Path(suite_dir))
        elif mode == "extract" and len(args) == 1:
            print(verify(sha, wheel, Path(suite_dir), Path(args[0])))
        else:
            raise ValueError("invalid input operation")
    except (
        AttributeError,
        KeyError,
        OSError,
        TypeError,
        ValueError,
        tarfile.TarError,
        zipfile.BadZipFile,
    ) as error:
        sys.exit(f"[default-suite] {error}")


if __name__ == "__main__":
    main()
