# syntax = docker/dockerfile:1.7
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG PYTHON_VERSION=3.11

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    PIP_NO_CACHE_DIR=1 \
    PIP_DEFAULT_TIMEOUT=300 \
    PIP_RETRIES=5 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    ACCEPT_EULA=Y \
    OMNI_KIT_ACCEPT_EULA=YES \
    PRIVACY_CONSENT=Y \
    TERM=xterm-256color

SHELL ["/bin/bash", "-o", "pipefail", "-c"]

RUN echo 'Acquire::Retries "5";' > /etc/apt/apt.conf.d/80-retries \
    && echo 'Acquire::https::Timeout "120";' >> /etc/apt/apt.conf.d/80-retries \
    && echo 'Acquire::http::Timeout "120";' >> /etc/apt/apt.conf.d/80-retries

RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl gpg \
    && curl --retry 5 --retry-delay 10 --retry-all-errors -fsSL \
        "https://keyserver.ubuntu.com/pks/lookup?op=get&search=0xF23C5A6CF475977595C89F51BA6932366A755776" \
        | gpg --dearmor -o /usr/share/keyrings/deadsnakes.gpg \
    && echo "deb [signed-by=/usr/share/keyrings/deadsnakes.gpg] https://ppa.launchpadcontent.net/deadsnakes/ppa/ubuntu jammy main" \
        > /etc/apt/sources.list.d/deadsnakes.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        cmake \
        curl \
        git \
        libasound2 \
        libdbus-1-3 \
        libegl1 \
        libfontconfig1 \
        libgl1 \
        libglu1-mesa \
        libglib2.0-0 \
        libgtk-3-0 \
        libice6 \
        libnss3 \
        libsm6 \
        libvulkan1 \
        libx11-6 \
        libx11-xcb1 \
        libxcb-cursor0 \
        libxcb-icccm4 \
        libxcb-image0 \
        libxcb-keysyms1 \
        libxcb-render-util0 \
        libxcb-xinerama0 \
        libxcb-xkb1 \
        libxcursor1 \
        libxext6 \
        libxi6 \
        libxinerama1 \
        libxkbcommon-x11-0 \
        libxrandr2 \
        libxrender1 \
        libxt6 \
        libxtst6 \
        libxxf86vm1 \
        python${PYTHON_VERSION} \
        python${PYTHON_VERSION}-dev \
        python${PYTHON_VERSION}-distutils \
        python${PYTHON_VERSION}-venv \
        unzip \
        vulkan-tools \
        wget \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python \
    && ln -sf /usr/bin/python${PYTHON_VERSION} /usr/local/bin/python3 \
    && curl --retry 5 --retry-delay 10 --retry-all-errors -fsSL https://bootstrap.pypa.io/get-pip.py -o /tmp/get-pip.py \
    && python /tmp/get-pip.py \
    && rm -f /tmp/get-pip.py \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/physicalai

RUN python -m pip install --upgrade pip \
    && python -m pip install -U \
        torch==2.7.0 \
        torchvision==0.22.0 \
        --index-url https://download.pytorch.org/whl/cu128 \
    && python -m pip install --upgrade \
        "isaacsim[all,extscache]==5.1.0" \
        --extra-index-url https://pypi.nvidia.com \
    && python -m pip install \
        pip==23 \
        setuptools==65 \
        flatdict==4.0.0 \
        huggingface-hub==0.35.3 \
        transformers==4.57.6

COPY dependencies/IsaacLab /workspace/physicalai/dependencies/IsaacLab
COPY packages/simulator /workspace/physicalai/packages/simulator

RUN test -x dependencies/IsaacLab/isaaclab.sh || \
    (echo "dependencies/IsaacLab is not initialized. Run 'git submodule update --init --recursive' before 'docker build'." >&2; exit 1)

RUN python -m pip install --no-deps \
        setuptools==65 \
        wheel==0.45.1 \
        toml==0.10.2 \
        packaging==23.0 \
        poetry-core==2.2.1 \
    && sed -i 's|-m pip install"|-m pip install --no-build-isolation"|' \
        dependencies/IsaacLab/isaaclab.sh \
    && cd dependencies/IsaacLab \
    && ./isaaclab.sh --install

RUN python -m pip install --no-deps numpy==1.26.0

RUN python -m pip install --upgrade \
        setuptools==80.10.2 \
        wheel==0.45.1 \
        cython==3.0.11 \
        toml==0.10.2 \
        packaging==24.2

# Newer pyarrow (e.g. 26) and pandas (3.1+) require NumPy 2; Isaac Sim needs numpy 1.26, and datasets (LeRobot) needs pyarrow>=21.
RUN printf "numpy==1.26.0\npyarrow==21.0.0\npandas==3.0.6\n" > /tmp/sim-constraints.txt \
    && python -m pip install --use-deprecated=legacy-resolver \
        --no-build-isolation \
        -c /tmp/sim-constraints.txt \
        -e packages/simulator \
    && python -m pip install --no-deps numpy==1.26.0 \
    && rm -f /tmp/sim-constraints.txt

RUN python -m pip install --upgrade pip==26.0.1 \
    && python -m pip install --no-deps numpy==1.26.0

# GR00T policy (lerobot[groot] without its flash-attn source build; the wheel is prebuilt for torch 2.7) and SmolVLA (num2words).
RUN python -m pip install --no-deps \
        decord==0.6.0 num2words==0.5.14 dm-tree==0.1.10 peft==0.22.0 timm==1.0.31 \
        "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3.post2/flash_attn-2.8.3.post2%2Bcu12torch2.7cxx11abiTRUE-cp311-cp311-linux_x86_64.whl"

# Earlier steps pull a stray CUDA 13 set (nvidia-cudnn-cu13 etc., required by nothing but each other).
# nvidia-cudnn-cu13 overwrites the cuDNN 9.7 files in nvidia/cudnn/ that torch 2.7 (cu128) loads; on drivers
# older than 580 every conv then fails with CUDNN_STATUS_NOT_INITIALIZED (ACT/Diffusion rollout crashes).
# Remove the CUDA 13 set and reinstall torch's exact CUDA 12 pins.
RUN python -m pip uninstall -y \
        nvidia-cudnn-cu13 nvidia-cusparselt-cu13 nvidia-nccl-cu13 nvidia-nvshmem-cu13 \
        nvidia-cublas nvidia-cuda-cccl nvidia-cuda-cupti nvidia-cuda-nvrtc nvidia-cuda-runtime \
        nvidia-cufft nvidia-cufile nvidia-cusolver nvidia-cusparse nvidia-nvjitlink nvidia-nvtx \
    && python -c "import importlib.metadata as m; print('\n'.join(r.split(';')[0].strip() for r in m.requires('torch') if r.startswith('nvidia')))" > /tmp/torch-cuda-pins.txt \
    && python -m pip install --no-deps --force-reinstall -r /tmp/torch-cuda-pins.txt \
    && rm -f /tmp/torch-cuda-pins.txt

CMD ["/bin/bash"]
