"""The one place where the MACE-OMAT-0 potential is loaded.

Grading containers run without network access, so the model must be a local
file. Search order:
  1. $TBC_MACE_MODEL (an explicit path);
  2. tbc/models/mace-omat-0-medium.model (placed by setup_offline.py);
  3. MACE's own cache, ~/.cache/mace/maceomat0mediummodel.
No path ever triggers a download: if none exists, a clear error says how to
fetch the file once (setup_offline.py), while network is still available.
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(HERE, "models", "mace-omat-0-medium.model")
MODEL_URL = "https://github.com/ACEsuit/mace-mp/releases/download/mace_omat_0/mace-omat-0-medium.model"
MODEL_SHA256 = "d4b14be9afa294eebdbe31a0280b26a0fa29715771e978cbfd3ca24e0d90307a"


def model_path():
    cands = [os.environ.get("TBC_MACE_MODEL"), MODEL_FILE,
             os.path.join(os.path.expanduser("~"), ".cache", "mace", "maceomat0mediummodel")]
    for p in cands:
        if p and os.path.isfile(p):
            return p
    raise RuntimeError(
        "MACE-OMAT-0 weights not found (looked in $TBC_MACE_MODEL, %s and ~/.cache/mace). "
        "Run `python setup_offline.py` once with network access, or set TBC_MACE_MODEL to the "
        "file downloaded from %s" % (MODEL_FILE, MODEL_URL))


def device():
    """$TBC_DEVICE if set, else CUDA when a GPU is visible (grading A100), else CPU."""
    d = os.environ.get("TBC_DEVICE")
    if d:
        return d
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def calculator(dtype="float64", dispersion=False):
    """ASE calculator: MACE-OMAT-0 (medium), optionally with D3(BJ) dispersion."""
    from mace.calculators import mace_mp
    return mace_mp(model=model_path(), default_dtype=dtype, device=device(), dispersion=dispersion)
