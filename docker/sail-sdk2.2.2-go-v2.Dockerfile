# PyTorch-for-SAIL 2.13 runtime environment on T-Head SAIL SDK v2.2 (hggcrt3).

ARG BASE_IMAGE=download.t-head.cn/docker_release/ppu:sdk2.2.2-hggcrt3-ubuntu24.04-py312-20261210
FROM ${BASE_IMAGE}

USER root
SHELL ["/bin/bash", "-o", "pipefail", "-c"]

ARG ALIYUN_PIP_INDEX=https://mirrors.ustc.edu.cn/pypi/simple/
ARG SAIL_PIP_INDEX=https://download.t-head.cn/artifactory/api/pypi/pypi_index/simple

ARG SAIL_PACKAGES="\
    triton==3.7.1+v0.1.0.sail2.2.0 \
    torch==2.13.0+v0.2.0.sail2.2.2 \
    torchvision==0.28.0+v0.1.0.sail2.2.2"

ARG TORCH_TARBALL=torch-2.13.0-oe-hggcrt3-ubuntu2404-py312-pccl-v2.2.3.tar.gz
ARG TORCH_URL=https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torch/2.13.0/2.13.0%2Bv0.2.0.ppu2.2.2/torch-2.13.0-oe-hggcrt3-ubuntu2404-py312-pccl-v2.2.3.tar.gz
ARG TORCH_SHA256=cec6e49828a3298036a3f2334f3c60a4f229fb9563f1e2519911a9b8f686732c
ARG TORCH_WHEEL=torch-2.13.0-cp312-cp312-linux_x86_64.whl
ARG TORCHVISION_TARBALL=torchvision-0.28.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-v2.2.3.tar.gz
ARG TORCHVISION_URL=https://art-pub.eng.t-head.cn/artifactory/ptgai-package/daily/PYPI/sail/torchvision/0.28.0/0.28.0%2Be6e55d4.ppu2.2.2/torchvision-0.28.0-oe-hggcrt3-pytorch2.13.0-ubuntu2404-py312-pccl-v2.2.3.tar.gz
ARG TORCHVISION_SHA256=8dd7f9a5090e400d496e2c18707729ddf62d999b055136df4e06246e9b0a9a9e
ARG TORCHVISION_WHEEL=torchvision-0.28.0-cp312-cp312-linux_x86_64.whl
ARG TRITON_WHEEL=triton-3.7.1+hggcrt3ubuntu2404oe-cp312-cp312-linux_x86_64.whl
ARG TRITON_URL=https://download.t-head.cn/artifactory/pypi_generic/triton/3.7.1+v0.1.0.sail2.2.0/triton-3.7.1+hggcrt3ubuntu2404oe-cp312-cp312-linux_x86_64.whl
ARG TRITON_SHA256=d9f1ae1661cd99fbd77362a67528f4c60617ff01f910446d5a80f20865026718

ARG PCCL_VERSION=2.2.3
ARG PCCL_HGGCRT=hggcrt3
ARG PCCL_OS=ubuntu2404
ARG PCCL_TARBALL=pccl_${PCCL_HGGCRT}_${PCCL_OS}-v${PCCL_VERSION}.tar.gz
ARG PCCL_URL=https://download.t-head.cn/artifactory/ptgai-generic-release/COMM/v${PCCL_VERSION}/${PCCL_TARBALL}

LABEL org.opencontainers.image.title="PyTorch-for-SAIL SDK v2.2.2 runtime" \
      org.opencontainers.image.description="PyTorch-for-SAIL 2.13.0 with triton and PCCL ${PCCL_VERSION} (SAIL / hggcrt3)"

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_ROOT_USER_ACTION=ignore \
    PIP_INDEX_URL=${SAIL_PIP_INDEX} \
    PPU_SDK=/usr/local/PPU_SDK \
    PCCL_HOME=/usr/local/pccl \
    PCCL_INCLUDE_DIR=/usr/local/pccl/include \
    PCCL_LIB_DIR=/usr/local/pccl/lib

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates \
        curl \
        git \
        wget \
    && rm -rf /var/lib/apt/lists/* \
    && git config --global --add safe.directory '*'
ENV PATH="/root/.cargo/bin:${PATH}"
RUN export RUSTUP_DIST_SERVER=https://mirrors.ustc.edu.cn/rust-static \
        RUSTUP_UPDATE_ROOT=https://mirrors.ustc.edu.cn/rust-static/rustup \
    && curl --proto '=https' --tlsv1.2 --retry 3 --retry-delay 2 -sSf https://sh.rustup.rs \
        | sh -s -- -y --no-modify-path --profile minimal \
    && rustc --version && cargo --version

RUN set -eux; \
    if [ -n "${PCCL_URL:-}" ]; then \
        tarball="/tmp/${PCCL_TARBALL}"; \
        curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 -o "${tarball}" "${PCCL_URL}"; \
        rm -rf "${PCCL_HOME}"; \
        tar zxf "${tarball}" -C /usr/local; \
        rm -f "${tarball}"; \
    elif [ -f "${PCCL_INCLUDE_DIR}/pccl.h" ] && [ -e "${PCCL_LIB_DIR}/libpccl.so" ]; then \
        echo "PCCL: using the copy bundled in the base image"; \
    else \
        echo "ERROR: no PCCL; pass --build-arg PCCL_URL=<${PCCL_TARBALL} link from https://developer.t-head.cn/download/index.html>" >&2; \
        exit 1; \
    fi; \
    test -f "${PCCL_INCLUDE_DIR}/pccl.h"; \
    test -e "${PCCL_LIB_DIR}/libpccl.so"; \
    ls -l "${PCCL_LIB_DIR}"/libpccl.so*

RUN python3 -m pip install --no-cache-dir \
        --index-url "${ALIYUN_PIP_INDEX}" \
        "absl-py==2.1.0" \
        "appdirs==1.4.4" \
        "asttokens==3.0.2" \
        "astunparse==1.6.3" \
        "attrs==26.1.0" \
        "audioread==3.0.1" \
        "build==1.6.1" \
        "cachetools==5.3.3" \
        "certifi==2026.7.22" \
        "cffi==1.17.1" \
        "charset-normalizer==3.5.2" \
        "click==8.3.3" \
        "cloud-tpu-client==0.10" \
        "cmake==4.4.3" \
        "coloredlogs==15.0.1" \
        "dataclasses==0.6" \
        "dateparser==1.1.7" \
        "decorator==5.1.1" \
        "dnspython==2.8.0" \
        "elastic-transport==8.17.1" \
        "elasticsearch==8.5.3" \
        "executing==2.2.1" \
        "expecttest==0.3.0" \
        "filelock==4.0.7" \
        "flatbuffers==23.1.4" \
        "fsspec==2026.9.0" \
        "future==0.18.2" \
        "google-api-core==1.34.1" \
        "google-api-python-client==1.8.0" \
        "google-auth==2.29.0" \
        "google-auth-httplib2==0.2.0" \
        "googleapis-common-protos==1.63.0" \
        "httplib2==0.22.0" \
        "huggingface-hub==0.17.3" \
        "humanfriendly==10.0" \
        "hypothesis==6.168.3" \
        "idna==3.20" \
        "importlib_metadata==9.0.1" \
        "intel-openmp==2021.1.1" \
        "iopath==0.1.10" \
        "ipython==9.17.1" \
        "ipython_pygments_lexers==1.1.1" \
        "jedi==0.20.0" \
        "Jinja2==3.1.6" \
        "joblib==1.4.2" \
        "lintrunner==0.13.1" \
        "llvmlite==0.50.0" \
        "MarkupSafe==3.0.3" \
        "matplotlib-inline==0.2.2" \
        "mkl==2021.1.1" \
        "mkl-include==2021.1.1" \
        "mpmath==1.3.0" \
        "networkx==3.7" \
        "ninja==1.13.2" \
        "numba==0.68.1" \
        "numpy==2.5.3" \
        "oauth2client==4.1.3" \
        "optree==0.20.0" \
        "packaging==26.3" \
        "parso==0.8.7" \
        "pathspec==1.1.1" \
        "pexpect==4.9.0" \
        "pillow==12.3.0" \
        "pip==26.2.1" \
        "pooch==1.6.0" \
        "portalocker==2.6.0" \
        "prompt_toolkit==3.0.53" \
        "protobuf==3.20.3" \
        "psutil==7.2.2" \
        "ptyprocess==0.7.0" \
        "pure_eval==0.2.4" \
        "pyasn1==0.6.5" \
        "pyasn1_modules==0.4.0" \
        "pycparser==2.21" \
        "Pygments==2.21.0" \
        "pyparsing==3.0.8" \
        "pyproject_hooks==1.3.3" \
        "python-dateutil==2.8.2" \
        "python-etcd==0.4.5" \
        "pytz==2022.1" \
        "pytz-deprecation-shim==0.1.0.post0" \
        "PyYAML==6.0.3" \
        "regex==2023.10.3" \
        "requests==2.34.2" \
        "resampy==0.4.2" \
        "rsa==4.9" \
        "safetensors==0.4.0" \
        "scikit_build_core==1.1.0" \
        "scikit-learn==1.4.2" \
        "scipy==1.18.1" \
        "setuptools==81.0.0" \
        "six==1.17.0" \
        "sortedcontainers==2.4.0" \
        "SoundFile==0.14.0" \
        "spin==0.18" \
        "stack-data==0.6.3" \
        "sympy==1.14.0" \
        "tbb==2021.1.1" \
        "threadpoolctl==3.1.0" \
        "tifffile==2022.10.10" \
        "tlparse==0.3.20" \
        "tokenizers==0.20.3" \
        "tqdm==4.64.0" \
        "traitlets==5.16.1" \
        "typing_extensions==4.16.0" \
        "tzdata==2022.7" \
        "tzlocal==4.2" \
        "uritemplate==3.0.1" \
        "urllib3==2.8.0" \
        "uv==0.12.21" \
        "wcwidth==0.9.1" \
        "wheel==0.48.0" \
        "zipp==4.1.0"

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && mkdir -p /tmp/sail-wheels/torch /tmp/sail-wheels/torchvision \
    && curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 \
        -o "/tmp/sail-wheels/torch/${TORCH_TARBALL}" "${TORCH_URL}" \
    && printf '%s  %s\n' "${TORCH_SHA256}" "/tmp/sail-wheels/torch/${TORCH_TARBALL}" | sha256sum -c - \
    && curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 \
        -o "/tmp/sail-wheels/torchvision/${TORCHVISION_TARBALL}" "${TORCHVISION_URL}" \
    && printf '%s  %s\n' "${TORCHVISION_SHA256}" "/tmp/sail-wheels/torchvision/${TORCHVISION_TARBALL}" | sha256sum -c - \
    && curl -fL --retry 3 --retry-delay 2 --connect-timeout 20 \
        -o "/tmp/sail-wheels/${TRITON_WHEEL}" "${TRITON_URL}" \
    && printf '%s  %s\n' "${TRITON_SHA256}" "/tmp/sail-wheels/${TRITON_WHEEL}" | sha256sum -c - \
    && python3 -I -c 'import sys, tarfile; from pathlib import PurePosixPath; archive, wheel = sys.argv[1:]; t = tarfile.open(archive); files = [m for m in t.getmembers() if not m.isdir()]; assert len(files) == 1 and files[0].isfile() and PurePosixPath(files[0].name).parts == (wheel,), "Archive must contain only the expected wheel"; assert all(m.isfile() or (m.isdir() and m.name in (".", "./")) for m in t.getmembers()), "Unexpected archive member"' \
        "/tmp/sail-wheels/torch/${TORCH_TARBALL}" "${TORCH_WHEEL}" \
    && python3 -I -c 'import sys, tarfile; from pathlib import PurePosixPath; archive, wheel = sys.argv[1:]; t = tarfile.open(archive); files = [m for m in t.getmembers() if not m.isdir()]; assert len(files) == 1 and files[0].isfile() and PurePosixPath(files[0].name).parts == (wheel,), "Archive must contain only the expected wheel"; assert all(m.isfile() or (m.isdir() and m.name in (".", "./")) for m in t.getmembers()), "Unexpected archive member"' \
        "/tmp/sail-wheels/torchvision/${TORCHVISION_TARBALL}" "${TORCHVISION_WHEEL}" \
    && tar zxf "/tmp/sail-wheels/torch/${TORCH_TARBALL}" -C /tmp/sail-wheels/torch \
    && tar zxf "/tmp/sail-wheels/torchvision/${TORCHVISION_TARBALL}" -C /tmp/sail-wheels/torchvision \
    && mv "/tmp/sail-wheels/torch/${TORCH_WHEEL}" "/tmp/sail-wheels/${TORCH_WHEEL}" \
    && mv "/tmp/sail-wheels/torchvision/${TORCHVISION_WHEEL}" "/tmp/sail-wheels/${TORCHVISION_WHEEL}" \
    && HGGCRT_VERSION="${PCCL_HGGCRT}" python3 -m pip install --no-cache-dir --no-deps \
        "/tmp/sail-wheels/${TRITON_WHEEL}" \
        "/tmp/sail-wheels/${TORCH_WHEEL}" \
        "/tmp/sail-wheels/${TORCHVISION_WHEEL}" \
    && rm -rf /tmp/sail-wheels \
    && for spec in ${SAIL_PACKAGES}; do \
        python3 -m pip show "${spec%%==*}" | grep -E '^(Name|Version):' || exit 1; \
    done

RUN source "${PPU_SDK}/envsetup.sh" >/dev/null \
    && source "${PCCL_HOME}/envsetup.sh" release >/dev/null \
    && echo "hgcc: $(hgcc --version 2>&1 | head -1)" \
    && python3 -c 'import torch, triton; print("torch", torch.__version__, "triton", triton.__version__, "distributed", torch.distributed.is_available())'

WORKDIR /workspace
CMD ["/bin/bash"]