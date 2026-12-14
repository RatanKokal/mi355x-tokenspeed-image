# TokenSpeed on MI355X (gfx950), built from source at a pinned commit, following upstream docker/Dockerfile.amd.
# Bench client = `vllm bench serve` (pip vllm, --no-deps, into the image Python, next to ROCm torch) so the sweep is
# byte-for-byte the same harness as mi355x-atom-image.
FROM lightseekorg/tokenspeed-runner-amd:rocm7.2.4-pytorch-2.14.0-gfx950

USER root

ARG TOKENSPEED_REF=aaeabd4ab9b337b130016006c640bb76dd1113d2
ARG VLLM_CLIENT_VERSION=0.31.0
ARG MAX_JOBS=16

ENV DEBIAN_FRONTEND=noninteractive \
    HF_HOME=/workspace/.cache/huggingface \
    HF_HUB_CACHE=/workspace/.cache/huggingface/hub \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PIP_EXTRA_INDEX_URL=https://download.pytorch.org/whl/rocm7.2

RUN apt-get update && apt-get install -y --no-install-recommends \
        git wget curl vim htop tmux pciutils python3-venv unzip \
        openmpi-bin libopenmpi-dev libssl-dev libnuma1 pkg-config \
    && rm -rf /var/lib/apt/lists/*

RUN python3 -m pip install --upgrade pip "setuptools<82" wheel && \
    python3 -m pip install cmake ninja huggingface_hub hf_transfer pandas && \
    python3 -c "import torch; v=torch.__version__; print('torch', v, 'hip', torch.version.hip); assert torch.version.hip and v.startswith('2.14.0'), v"

# AWS CLI v2 (credentials are passed as env vars at run time, never baked in)
RUN curl -fsSL https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip -o /tmp/awscliv2.zip \
    && unzip -q /tmp/awscliv2.zip -d /tmp && /tmp/aws/install \
    && rm -rf /tmp/aws /tmp/awscliv2.zip && aws --version

# TokenSpeed from source at a pinned commit (same install order as upstream Dockerfile.amd)
RUN git clone https://github.com/lightseekorg/tokenspeed.git /opt/tokenspeed && \
    git -C /opt/tokenspeed checkout "$TOKENSPEED_REF"
WORKDIR /opt/tokenspeed
RUN MAX_JOBS=${MAX_JOBS} \
    python3 -m pip install --force-reinstall --no-deps ./tokenspeed-kernel-amd --no-build-isolation && \
    MAX_JOBS=${MAX_JOBS} TOKENSPEED_KERNEL_BACKEND=rocm \
    python3 -m pip install tokenspeed-kernel/python/ --no-build-isolation && \
    WORKSPACE=/opt/tokenspeed bash test/ci_system/install_tokenspeed_engine.sh && \
    python3 -m pip install ./python --no-build-isolation && \
    python3 test/ci_system/verify_rocm_stack.py mooncake \
        tokenspeed-kernel/python/requirements/rocm-thirdparty.txt

# Benchmark client: vllm installed --no-deps into the image's own Python (the one that has ROCm torch). A venv with
# --system-site-packages could not see the base image's torch. Plain `pip install` below never upgrades already-satisfied
# packages, so torch/transformers stay as the base image has them.
RUN python3 -m pip install --no-cache-dir --no-deps "vllm==${VLLM_CLIENT_VERSION}" && \
    python3 -m pip install --no-cache-dir aiohttp datasets pillow regex cachetools pydantic openai tqdm numpy pandas \
        transformers pybase64 cbor2 msgspec partial-json-parser py-cpuinfo setproctitle blake3 cloudpickle diskcache \
        fastapi uvicorn prometheus-client prometheus-fastapi-instrumentator psutil pyyaml requests typing_extensions && \
    python3 -c "import torch; v=torch.__version__; assert torch.version.hip and v.startswith('2.14.0'), v"

# Build-time smoke tests: fail the image if the server CLI or the bench client is broken
RUN set -eux; \
    python3 -m pip check || echo 'pip check reported issues'; \
    python3 -c "import torch; print('torch', torch.__version__, torch.version.hip)"; \
    tokenspeed env; tokenspeed serve --help >/dev/null; \
    vllm bench serve --help >/dev/null; \
    python3 -c "import torch; assert torch.version.hip"

COPY scripts/ /opt/scripts/
RUN chmod +x /opt/scripts/*.sh

WORKDIR /workspace
ENTRYPOINT []
CMD ["/bin/bash"]
