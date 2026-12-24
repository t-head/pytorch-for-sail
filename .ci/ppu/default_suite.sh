#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
INPUTS="$ROOT/.ci/ppu/default_suite_inputs.py"

fail() {
    printf '[default-suite] %s\n' "$*" >&2
    exit 1
}

checkout_sha() {
    git -C "$ROOT" -c safe.directory="$ROOT" rev-parse --verify HEAD
}

build_inputs() {
    # Run in the Sailify tree after building the wheel.
    [[ "$PWD" == "${SAILIFY_OUTPUT_DIR:?}" ]] || fail 'not in the Sailify build tree'
    shopt -s nullglob
    local wheels=("${WHEELHOUSE:?}"/torch-*.whl)
    [[ ${#wheels[@]} == 1 ]] || fail 'expected exactly one built torch wheel'
    local sha
    sha=$(checkout_sha)
    local venv="${BUILD_ROOT:?}/suite-venv"
    python3 -m venv --system-site-packages "$venv"
    "$venv/bin/python" -I -m pip install --no-deps --force-reinstall "${wheels[0]}"
    local torch_prefix
    torch_prefix=$("$venv/bin/python" -I -c 'import torch; print(torch.utils.cmake_prefix_path)')

    local src name
    for src in custom_operator custom_backend jit_hooks; do
        case "$src" in
            custom_operator) name=custom-op-build ;;
            custom_backend) name=custom-backend-build ;;
            jit_hooks) name=jit-hook-build ;;
        esac
        local target="build/custom_test_artifacts/$name"
        cmake -S "test/$src" -B "$target" -G Ninja \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$torch_prefix" \
            -DPython_EXECUTABLE="$venv/bin/python"
        cmake --build "$target"
    done

    python3 "$ROOT/tools/stats/export_test_times.py"
    python3 "$INPUTS" build "$sha" "$WHEELHOUSE" "$WHEELHOUSE/default-suite"
}

check_checkout() {
    [[ "${SOURCE_SHA:-}" =~ ^[0-9a-f]{40}$ ]] || fail 'expected a full PR head SHA'
    local actual
    actual=$(checkout_sha)
    [[ "$actual" == "$SOURCE_SHA" ]] || fail 'checkout does not match the PR head SHA'
}

install_deps() {
    # Select only generic upstream CI dependencies, retaining Python version constraints.
    local requirements="$1/requirements.txt"
    python - "$requirements" <<'PY'
import re
import sys
from pathlib import Path

wanted = set("""
    dill flatbuffers junitparser lark librosa numba numpy pandas ninja opt-einsum
    optree pillow protobuf psutil xdoctest pygments scikit-image scipy
    unittest-xml-reporting redis pytest-cpp z3-solver tensorboard
""".split())
requirements = Path(".ci/docker/requirements-ci.txt").read_text().splitlines()
selected = [line for line in requirements if re.split(r"[<>=;\s]", line, 1)[0].lower() in wanted]
missing = wanted - {re.split(r"[<>=;\s]", line, 1)[0].lower() for line in selected}
if missing:
    sys.exit(f"[default-suite] missing community dependency entries: {', '.join(sorted(missing))}")
Path(sys.argv[1]).write_text("\n".join(selected) + "\n")
PY
    bash .ci/ppu/install_test_deps.sh
    python -m pip install -r "$requirements" cmake==3.31.10 build setuptools wheel requests
    if [[ "$TEST_CONFIG" == default && "$SHARD_NUMBER" == 1 ]] && ! command -v valgrind >/dev/null; then
        apt-get update
        apt-get install -y --no-install-recommends valgrind
    fi

    # Use companion packages from the image or PPU index without replacing the built wheel.
    local package
    for package in torchvision torchcomms; do
        if ! (cd /tmp && python -c "import $package"); then
            env -u PIP_EXTRA_INDEX_URL -u PIP_FIND_LINKS PIP_CONFIG_FILE=/dev/null \
                python -m pip install --index-url "${PIP_INDEX:?}" --only-binary=:all: \
                --no-deps --force-reinstall "$package"
        fi
    done
    # Install spmd_types at the upstream pin without NVIDIA dependencies, then probe all three packages.
    python -m pip install --no-deps --no-build-isolation \
        "git+https://github.com/meta-pytorch/spmd_types.git@$(<.github/ci_commit_pins/spmd_types.txt)"
    (cd /tmp && python - <<'PY'
import os
import tempfile
from datetime import timedelta

import spmd_types
import torch
import torchcomms
import torchvision

boxes = torch.tensor([[0., 0., 1., 1.]], device="cuda")
assert torchvision.ops.nms(boxes, boxes[:, 0], 0.5).tolist() == [0], "torchvision CUDA ops failed on PPU"
# Exercise a single-rank PCCL collective so Gloo alone cannot satisfy the distributed check.
assert torchcomms.is_backend_built("gloo"), "torchcomms is missing the Gloo backend"
with tempfile.TemporaryDirectory() as directory:
    os.environ.update(RANK="0", WORLD_SIZE="1", LOCAL_RANK="0")
    store = torch.distributed.FileStore(f"{directory}/store", 1)
    comm = torchcomms.new_comm(
        "nccl", torch.device("cuda:0"), store=store, name="ppu-preflight",
        timeout=timedelta(seconds=60),
    )
    try:
        value = torch.ones(1, device="cuda")
        comm.all_reduce(value, torchcomms.ReduceOp.SUM, async_op=False)
        torch.cuda.synchronize()
        assert value.item() == 1, "torchcomms collective failed on PPU"
    finally:
        comm.finalize()
PY
    )
}

check_device() (
    cd /tmp
    python - "$1" "$PPU_CARDS" "$TEST_CONFIG" <<'PY'
import json
import sys
from importlib.metadata import distribution
from pathlib import Path

import torch

wheel = distribution("torch")
origin = json.loads(wheel.read_text("direct_url.json") or "{}")
assert origin.get("archive_info", {}).get("hashes", {}).get("sha256") == sys.argv[1], "wrong torch wheel"
assert Path(torch.__file__).resolve() == Path(wheel.locate_file("torch/__init__.py")).resolve(), "wrong torch import"
# This branch builds native SAIL, which uses torch.version.sail; torch.version.ppu identifies CUDA-compatible builds.
assert getattr(torch.version, "sail", None) or getattr(torch.version, "ppu", None), "not a PPU wheel"
cards = int(sys.argv[2])
assert torch.cuda.is_available() and torch.cuda.device_count() == cards, f"expected {cards} visible PPU devices"
for index in range(cards):
    device = torch.device("cuda", index)
    x = torch.tensor([1., 2.], device=device)
    y = x + x
    assert y.device == device, "operation did not return a PPU tensor"
    torch.cuda.synchronize(device)
    assert y.tolist() == [2., 4.], "PPU tensor operation returned an unexpected result"

if sys.argv[3] == "inductor":
    from torch._inductor.utils import run_and_get_code

    @torch.compile(backend="inductor", fullgraph=True)
    def compiled(x):
        return x + x

    y, sources = run_and_get_code(compiled, x)
    torch.cuda.synchronize(x.device)
    assert y.device == x.device and y.tolist() == [2., 4.]
    assert any("async_compile.triton(" in source for source in sources), "Inductor did not generate a Triton kernel"
    print("[ppu-ci] Inductor Triton kernel generated and executed on PPU")
PY
)

check_collective() (
    cd /tmp
    cat > "$1/pccl_preflight.py" <<'PY'
import os
from datetime import timedelta

import torch
import torch.distributed as dist

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", timeout=timedelta(seconds=60))
try:
    assert dist.get_world_size() == 2 and dist.get_rank() == rank
    value = torch.tensor([rank + 1], device=torch.device("cuda", rank))
    dist.all_reduce(value)
    torch.cuda.synchronize()
    assert value.item() == 3, "two-rank PCCL all_reduce returned an unexpected result"
    print(f"[ppu-ci] PCCL all_reduce passed on rank {rank}, device {torch.cuda.current_device()}")
finally:
    dist.destroy_process_group()
PY
    timeout 180 python -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node=2 "$1/pccl_preflight.py"
)

prepare_td() {
    if [[ "${NO_TD:-}" == 1 ]]; then
        echo '[ppu-ci] TD disabled by PR test options; running unpruned candidates'
    elif [[ -n "${TD_DIR_REL:-}" ]] && python3 - "$ROOT/$TD_DIR_REL" "$SOURCE_SHA" <<'PY'
import json
import math
import sys
from pathlib import Path

from tools.testing.target_determination.heuristics.interface import TestPrioritizations

root = Path(sys.argv[1])
try:
    if (root / "td-source-sha.txt").read_text().strip() != sys.argv[2]:
        sys.exit(1)
    data = json.loads((root / "td_results.json").read_text())
    scores = [score for _, score in data["_test_scores"]]
    if not all(type(score) in (int, float) and math.isfinite(score) for score in scores):
        sys.exit(1)
    if not any(score != 0 for score in scores):
        sys.exit(1)
    results = TestPrioritizations.from_json(data)
    results.validate()
except (AssertionError, AttributeError, KeyError, OSError, OverflowError, TypeError, ValueError):
    sys.exit(1)
PY
    then
        cp "$ROOT/$TD_DIR_REL/td_results.json" .additional_ci_files/td_results.json
        export NO_TD=0
        echo '[ppu-ci] validated TD results available to the community test runner'
        return
    else
        echo '[ppu-ci] TD results missing or invalid; running unpruned candidates'
    fi
    export NO_TD=1
}

run_shard() {
    local scratch expected_wheel
    scratch=$(mktemp -d)
    expected_wheel=$(python3 "$INPUTS" extract "$SOURCE_SHA" "$WHEEL_DIR" "$SUITE_DIR" "$scratch")
    [[ ! -e build && ! -L build && ! -e .additional_ci_files && ! -L .additional_ci_files ]] \
        || fail 'test input destination is not clean'
    mv "$scratch/build" "$scratch/.additional_ci_files" "$ROOT/"

    unset PYTHONPATH PYTHONOPTIMIZE TESTS_TO_INCLUDE TESTS_TO_EXCLUDE INCLUDE_CLAUSE EXCLUDE_CLAUSE
    unset PYTHON_TEST_EXTRA_OPTION IN_WHEEL_TEST PYTORCH_TEST_RERUN_DISABLED_TESTS REENABLED_ISSUES
    unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT
    # Preserve upstream CI test behavior without passing reporting job IDs or credentials.
    unset JOB_ID AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN
    export AWS_EC2_METADATA_DISABLED=true CI=true PYTHONUNBUFFERED=1
    prepare_td
    export SDK_INSTALL_DIR="${SDK_INSTALL_DIR:-/usr/local}"
    export PPU_SDK="$SDK_INSTALL_DIR/PPU_SDK"
    source .ci/ppu/sdk_env.sh
    source .ci/ppu/install_pccl.sh
    export UMD_PLATFORM_TYPE=1 HGGC_DRIVER_CANDIDATE=UMD
    python3 -m venv --system-site-packages "$scratch/venv"
    export PATH="$scratch/venv/bin:$PATH"
    PIP_FORCE_REINSTALL=1 bash .ci/ppu/install_wheel.sh
    local torch_dir
    torch_dir=$(python -I -c 'import pathlib, torch; print(pathlib.Path(torch.__file__).parent)')
    export PPU_SUITE_TORCH_DIR="$torch_dir"
    export LD_LIBRARY_PATH="$torch_dir/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    python -c 'import sys; from pathlib import Path; print("torch @", Path(sys.argv[1]).as_uri())' \
        "$WHEEL_DIR"/torch-*.whl > "$scratch/constraints.txt"
    export PIP_CONSTRAINT="$scratch/constraints.txt"
    bash .ci/ppu/install_triton.sh

    local marker="sha=$SOURCE_SHA config=$TEST_CONFIG shard=$SHARD_NUMBER cards=$PPU_CARDS"
    printf '[ppu-ci] device-check=started %s\n' "$marker"
    if TORCHINDUCTOR_FORCE_DISABLE_CACHES=1 check_device "$expected_wheel" &&
        { [[ "$TEST_CONFIG" != distributed ]] || check_collective "$scratch"; }; then
        printf '[ppu-ci] device-check=passed %s\n' "$marker"
    else
        printf '[ppu-ci] device-check=failed %s\n' "$marker"
        exit 1
    fi
    install_deps "$scratch"

    export CUSTOM_TEST_ARTIFACT_BUILD_DIR="$ROOT/build/custom_test_artifacts"
    # Select the timing snapshot by the upstream JOB_NAME, not the PPU check name.
    if [[ "$TEST_CONFIG" == inductor ]]; then
        export JOB_NAME=linux-jammy-rocm-py3.10-mi350
    else
        export JOB_NAME=linux-jammy-cuda13.0-py3.10-gcc11
    fi
    export BUILD_ENVIRONMENT=ppu-linux-ubuntu24.04-py3.12-cuda
    export PPU_COMMUNITY_SUITE=1 TEST_CONFIG NUM_TEST_SHARDS
    exec bash .ci/pytorch/test.sh
}

case "${1:-}" in
    build) build_inputs ;;
    verify|test)
        cd "$ROOT"
        case "${TEST_CONFIG:-}:${PPU_CARDS:-}" in
            default:1|inductor:1|distributed:2) ;;
            *) fail 'expected default or inductor on one card, or distributed on two cards' ;;
        esac
        [[ "${NUM_TEST_SHARDS:-}" =~ ^[1-9][0-9]*$ ]] || fail 'expected a positive shard count'
        [[ "${SHARD_NUMBER:-}" =~ ^[1-9][0-9]*$ ]] && (( SHARD_NUMBER <= NUM_TEST_SHARDS )) \
            || fail "expected a shard between 1 and $NUM_TEST_SHARDS"
        check_checkout
        export WHEEL_DIR="$ROOT/${WHEEL_DIR_REL:?}"
        SUITE_DIR="$ROOT/${SUITE_DIR_REL:?}"
        if [[ "$1" == verify ]]; then
            python3 "$INPUTS" verify "$SOURCE_SHA" "$WHEEL_DIR" "$SUITE_DIR"
        else
            run_shard
        fi
        ;;
    *) fail 'usage: default_suite.sh {build|verify|test}' ;;
esac
