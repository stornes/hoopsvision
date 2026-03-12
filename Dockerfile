# ─────────────────────────────────────────────────────────────────────────────
# Stage 1 — Builder
# Install all Python dependencies and compile the package.
# ─────────────────────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-base-ubuntu24.04 AS builder

# Avoid interactive prompts during package installation
ENV DEBIAN_FRONTEND=noninteractive

# Install Python 3.12, pip, and the build toolchain
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-dev \
        python3.12-venv \
        python3-pip \
        build-essential \
        git \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Create a virtualenv so the runtime stage can copy it cleanly
RUN python3.12 -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Upgrade pip inside the venv
RUN pip install --upgrade pip setuptools wheel

WORKDIR /build

# Copy dependency specification first to exploit layer caching —
# this layer only rebuilds when pyproject.toml changes.
COPY pyproject.toml ./

# Install all runtime dependency groups (vision, db, reports).
# We explicitly exclude the dev extras so the image stays lean.
# Torch is pulled with the CPU-fallback index first; at runtime
# the NVIDIA driver + CUDA 12.8 libs on the host provide GPU support.
RUN pip install --no-cache-dir ".[vision,db,reports]" \
    --extra-index-url https://download.pytorch.org/whl/cu128

# Copy the full source tree and install the package itself (editable
# install is not appropriate in Docker; we do a normal install so that
# the console_scripts entry-point is correctly generated).
COPY src/ ./src/
RUN pip install --no-cache-dir --no-deps .


# ─────────────────────────────────────────────────────────────────────────────
# Stage 2 — Runtime
# Minimal image: Python runtime + CUDA runtime libs only.
# No compilers, no build headers, no pip.
# ─────────────────────────────────────────────────────────────────────────────
FROM nvidia/cuda:12.8.0-base-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

# Install only the Python interpreter — no pip, no build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 \
        python3.12-venv \
        libpython3.12 \
        # Required by OpenCV headless at runtime
        libglib2.0-0 \
        libsm6 \
        libxext6 \
        libxrender1 \
    && rm -rf /var/lib/apt/lists/*

# Bring in the pre-built virtualenv from the builder stage
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Copy application source
COPY src/ /app/src/

WORKDIR /app

# ── Security: run as a non-root user ────────────────────────────────────────
RUN groupadd --gid 1001 hoopsvision \
    && useradd --uid 1001 --gid hoopsvision --shell /bin/bash --create-home hoopsvision \
    && chown -R hoopsvision:hoopsvision /app

USER hoopsvision

# ── Image metadata ───────────────────────────────────────────────────────────
LABEL maintainer="HoopsVision Team <team@hoopsvision.io>" \
      version="0.1.0" \
      description="HoopsVision 2026 — basketball video analysis: player tracking, pose estimation, scouting reports"

# ── Health check ─────────────────────────────────────────────────────────────
# Verifies the package is importable; runs every 30 s after a 15 s start delay.
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD python -c "import hoopsvision" || exit 1

# ── Entry point ──────────────────────────────────────────────────────────────
ENTRYPOINT ["hoopsvision"]
CMD ["--help"]
