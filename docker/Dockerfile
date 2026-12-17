# ==========================================
# Base Image
# ==========================================

FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel


# ==========================================
# Build Arguments
# ==========================================

# Python package mirror.
# Default: Tsinghua PyPI mirror for users in China.
# Can be overridden during Docker build.

ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple


# ==========================================
# Environment Variables
# ==========================================

ENV DEBIAN_FRONTEND=noninteractive

ENV PYTHONUNBUFFERED=1

ENV PYTHONDONTWRITEBYTECODE=1

ENV PIP_INDEX_URL=${PIP_INDEX_URL}

ENV PIP_DISABLE_PIP_VERSION_CHECK=1


# ==========================================
# System Dependencies
# ==========================================

RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*


# ==========================================
# Working Directory
# ==========================================

WORKDIR /workspace/AS3R


# ==========================================
# Copy AS3R Package Files
# ==========================================

COPY pyproject.toml README.md LICENSE ./

COPY src/as3r/ ./src/as3r/


# ==========================================
# Install AS3R
# ==========================================

RUN python -m pip install --no-cache-dir -e .


# ==========================================
# Default Command
# ==========================================

CMD ["/bin/bash"]