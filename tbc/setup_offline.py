"""One-time setup, run while network access is still available (e.g. when a
challenge Docker image is built). Afterwards everything runs offline:

  1. downloads the MACE-OMAT-0 (medium) weights to tbc/models/ and checks
     their SHA-256 (skipped if a valid copy is already there);
  2. checks that every Python dependency imports;
  3. checks the cached phonon data for every library crystal and orientation;
  4. runs one fast-tier prediction end to end.

Usage:  python setup_offline.py        (exit code 0 = ready for offline use)
"""
import hashlib, importlib, os, shutil, subprocess, sys, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from mace_model import MODEL_FILE, MODEL_URL, MODEL_SHA256, NOU_FILE, NOU_URL, NOU_SHA256  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_model():
    if os.path.isfile(MODEL_FILE) and sha256(MODEL_FILE) == MODEL_SHA256:
        print(f"[ok] MACE-OMAT-0 weights present: {MODEL_FILE}")
        return
    os.makedirs(os.path.dirname(MODEL_FILE), exist_ok=True)
    cache = os.path.join(os.path.expanduser("~"), ".cache", "mace", "maceomat0mediummodel")
    if os.path.isfile(cache) and sha256(cache) == MODEL_SHA256:
        shutil.copyfile(cache, MODEL_FILE)
        print(f"[ok] copied MACE-OMAT-0 weights from {cache}")
        return
    print(f"[..] downloading MACE-OMAT-0 weights from {MODEL_URL}")
    tmp = MODEL_FILE + ".part"
    urllib.request.urlretrieve(MODEL_URL, tmp)
    got = sha256(tmp)
    if got != MODEL_SHA256:
        os.remove(tmp)
        raise SystemExit(f"[FAIL] checksum mismatch for the downloaded weights: {got}")
    os.replace(tmp, MODEL_FILE)
    print(f"[ok] MACE-OMAT-0 weights saved to {MODEL_FILE}")


def fetch_no_u():
    """The weights used where a +U metal meets O or F (mace_model.mixed_u)."""
    if not (os.path.isfile(NOU_FILE) and sha256(NOU_FILE) == NOU_SHA256):
        urllib.request.urlretrieve(NOU_URL, NOU_FILE + ".part")
        if sha256(NOU_FILE + ".part") != NOU_SHA256:
            os.remove(NOU_FILE + ".part"); raise SystemExit("[FAIL] checksum mismatch for " + NOU_URL)
        os.replace(NOU_FILE + ".part", NOU_FILE)
    print(f"[ok] MACE MatPES-PBE weights present: {NOU_FILE}")


def check_imports():
    for mod in ("numpy", "scipy", "matplotlib", "ase", "phonopy", "spglib", "torch", "mace", "torch_dftd", "rdkit"):
        importlib.import_module(mod)
    print("[ok] all Python dependencies import")


def check_caches():
    from materials import CRYSTALS
    from model import NK_SPEC, NZ_SPEC
    miss = []
    for n, spec in CRYSTALS.items():
        if not os.path.exists(os.path.join(HERE, "data", "phonons", f"{n}.npz")):
            miss.append(f"{n} (phonons)")
        for nm in spec["normals"]:
            if not os.path.exists(os.path.join(HERE, "data", "phonons", "channels", f"{n}_{nm}_{NK_SPEC}_{NZ_SPEC}.npz")):
                miss.append(f"{n}/{nm} (channels)")
    if miss:
        raise SystemExit("[FAIL] missing cached phonon data: " + ", ".join(miss))
    print(f"[ok] cached phonons and channel spectra for all {len(CRYSTALS)} library crystals")


def smoke():
    out = subprocess.run([sys.executable, os.path.join(HERE, "tbc.py"), "AlN/0001", "GaN/0001", "--T", "300", "--json"],
                         capture_output=True, text=True, cwd=HERE)
    if out.returncode != 0 or '"G"' not in out.stdout:
        raise SystemExit("[FAIL] end-to-end prediction failed:\n" + out.stderr[-2000:])
    print("[ok] end-to-end prediction (AlN/GaN, 300 K)")


if __name__ == "__main__":
    fetch_model()
    fetch_no_u()
    check_imports()
    check_caches()
    smoke()
    print("READY: the framework now runs without network access.")
