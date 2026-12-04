# Grand Challenge 05 — thermal boundary conductance framework, packaged to run
# WITHOUT network access (as in the challenge's grading containers).
#
#   docker build -t tbc-gc05 .
#   docker run --rm --network none tbc-gc05 python tbc.py AlN/0001 GaN/0001 --T 100:800:100
#   docker run --rm --network none tbc-gc05 bash -c "python -m pytest -q tests/ && python make_report.py"
#
# Network is needed only while building (Python packages and the MACE-OMAT-0
# weights, which setup_offline.py downloads and checks by SHA-256).
ARG BASE=python:3.12-slim
FROM ${BASE}
# CPU-only torch wheels by default; build with --build-arg TORCH_INDEX= to use plain PyPI
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu

ENV PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 MPLBACKEND=Agg
WORKDIR /workspace/DiscoveredMaterials/tbc

# pinned stack, CPU-only torch
COPY tbc/requirements.lock /tmp/requirements.lock
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then export PIP_CERT=/run/secrets/ca_bundle; fi; \
    pip install --no-cache-dir ${TORCH_INDEX:+--extra-index-url $TORCH_INDEX} -r /tmp/requirements.lock \
    && pip install --no-cache-dir pytest

COPY . /workspace/DiscoveredMaterials

# fetch + verify the MACE weights, check caches, run one prediction
RUN --mount=type=secret,id=ca_bundle,required=false \
    if [ -f /run/secrets/ca_bundle ]; then export SSL_CERT_FILE=/run/secrets/ca_bundle; fi; \
    python setup_offline.py

CMD ["bash"]
