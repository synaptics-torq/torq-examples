# Unified image for TorqExamplesTest pytest and model preparation.
# The current setup flow downloads pre-compiled models; the compiler wheel is
# included so future model conversion can run without changing the base image.
FROM --platform=linux/amd64 ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_DISABLE_TELEMETRY=1

ARG HOST_UID=1000
ARG HOST_GID=1000
ARG TORQ_HOST_COMPILER_WHEEL

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3.12 python3.12-venv python3-pip adb \
        libstdc++6 ca-certificates git \
    && rm -rf /var/lib/apt/lists/*

COPY host-wheel/ /tmp/host-wheel/

RUN set -eux; \
    test -n "${TORQ_HOST_COMPILER_WHEEL}"; \
    wheel="/tmp/host-wheel/${TORQ_HOST_COMPILER_WHEEL}"; \
    test -s "${wheel}"; \
    python3.12 -m venv /opt/host-compiler-venv; \
    /opt/host-compiler-venv/bin/python -m pip install --no-cache-dir "${wheel}"; \
    /opt/host-compiler-venv/bin/python -c \
        "from torq.lab.pipeline.remote import ADBCommandRunner"; \
    rm -rf /tmp/host-wheel

ENV PATH="/opt/host-compiler-venv/bin:${PATH}" \
    PYTHONPATH="/opt/host-compiler-venv/lib/python3.12/site-packages"

RUN mkdir -p /work && chown "${HOST_UID}:${HOST_GID}" /work

ENV HOME=/work
USER ${HOST_UID}:${HOST_GID}
WORKDIR /work
