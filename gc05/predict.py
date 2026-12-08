"""Grand Challenge 05 predictor (/workspace/predict.py).

The method is the frozen thermal-boundary-conductance model of
DiscoveredMaterials/tbc; tbc/gc05.py turns the harness's structure files into
its inputs (see /workspace/METHOD.md). Runs without network access: the
MACE-OMAT-0 weights and the phonon caches are inside the image.
"""
import os
import sys

TBC = os.environ.get("TBC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "DiscoveredMaterials", "tbc"))
sys.path.insert(0, TBC)

from gc05 import NAME, predict  # noqa: E402,F401  (loaded once by the harness)
