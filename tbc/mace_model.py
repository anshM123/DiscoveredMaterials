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
# The same architecture fine-tuned on MatPES-PBE, for contacts with mixed_u() below
NOU_FILE = os.path.join(HERE, "models", "mace-matpes-pbe-omat-ft.model")
NOU_URL = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_matpes_0/MACE-matpes-pbe-omat-ft.model"
NOU_SHA256 = "e618ad582b84239905b9c3b77ce6e9ce111b0ecd1533223a1a6aac7a696b8aa0"
U_METALS = {"Co", "Cr", "Fe", "Mn", "Mo", "Ni", "V", "W"}


def mixed_u(symbols):
    """True if a Hubbard-U metal of the Materials Project settings meets O or F. OMat24 (the training
    set of MACE-OMAT-0) computes such cells with PBE+U and the pure metal with PBE; the energy offset
    acts as a spurious repulsion between the metal and the oxide (Warford et al., arXiv:2601.21056).
    MatPES has no +U."""
    s = set(symbols)
    return bool(s & U_METALS) and bool(s & {"O", "F"})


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


_GPU = {"off": False, "failures": 0, "checked": False}


def gpu_failed(err):
    """Continue on the CPU after a GPU error (memory, driver, unsupported card, wrong numbers)."""
    _GPU["off"] = True; _GPU["failures"] += 1
    print(f"[gpu] {type(err).__name__}: {str(err)[:160]} -> using the CPU", flush=True)
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass


def gpu_retry():
    """Give the GPU another chance for the next structure (not after three failures).
    True if the device changed."""
    if _GPU["off"] and _GPU["failures"] < 3:
        _GPU["off"] = False
        return True
    return False


def device():
    """$TBC_DEVICE if set, else CUDA when a GPU is visible (grading A100), else CPU;
    always the CPU while the GPU is switched off by gpu_failed."""
    d = os.environ.get("TBC_DEVICE")
    if _GPU["off"]:
        return "cpu"
    if d:
        return d
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def _check_gpu(make):
    """Once per process: the GPU must reproduce the CPU's forces on a small distorted cell."""
    import numpy as np
    from ase.build import bulk
    f = []
    for d in ("cuda", "cpu"):
        a = bulk("Si", "diamond", a=5.43, cubic=True); a.rattle(0.05, seed=1); a.calc = make(d); f.append(a.get_forces())
    err = float(np.abs(f[0] - f[1]).max())
    if not err < 1e-3:
        raise RuntimeError(f"GPU and CPU forces differ by {err:.2g} eV/A")
    _GPU["checked"] = True


def calculator(dtype="float64", dispersion=False, no_u=False):
    """ASE calculator: MACE-OMAT-0 (medium), optionally with D3(BJ) dispersion; no_u: the model
    without +U data (MACE-OMAT-0 if its file is missing)."""
    from mace.calculators import mace_mp
    path = model_path()
    if no_u:
        if os.path.isfile(NOU_FILE):
            path = NOU_FILE
        else:
            print("[mace] weights without +U not found, using MACE-OMAT-0:", NOU_FILE, flush=True)
    make = lambda d: mace_mp(model=path, default_dtype=dtype, device=d, dispersion=dispersion)
    if device() == "cuda":
        try:
            if not _GPU["checked"]:
                _check_gpu(make)
            return make("cuda")
        except Exception as e:
            gpu_failed(e)
    return make(device())
