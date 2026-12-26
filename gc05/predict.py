"""Grand Challenge 05 predictor (/workspace/predict.py), entry 2.

Structure-only model without constants fitted to conductances: phonons, contact
couplings and their thermal modulation all come from MACE-OMAT-0 on the supplied
files (DiscoveredMaterials/tbc/structure_model.py; see /workspace/METHOD.md).
Runs without network access: the weights are inside the image.
"""
import os
import sys

TBC = os.environ.get("TBC_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "DiscoveredMaterials", "tbc"))
sys.path.insert(0, TBC)

from structure_model import NAME, predict  # noqa: E402,F401  (loaded once by the harness)
