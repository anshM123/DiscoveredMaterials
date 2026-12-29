"""Does the entry-2 model run on this GPU and give the CPU's answers?

    python gc05/gpu_check/gpu_check.py            (from the repository's top folder)

Runs five of our own interface structures (471 to 1580 atoms) through the same predict() as the
submission, with nothing falling back silently, and compares with answers computed on a CPU.
Writes gpu_check_result.txt next to this file. `--write-reference` (CPU) renews the answers.
"""
import json, os, platform, subprocess, sys, time, traceback, warnings

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); TBC = os.path.join(HERE, "..", "..", "tbc"); sys.path.insert(0, TBC)
REF, OUT, TEMPS = os.path.join(HERE, "cpu_reference.json"), os.path.join(HERE, "gpu_check_result.txt"), [2, 100, 300, 700]
NAMES = ["Si111_Al", "sam_S", "dia_Al_H", "dia_Ti_Cu", "sap_Ti_Au"]
lines = []


def say(*a):
    s = " ".join(map(str, a)); lines.append(s); print(s, flush=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main():
    write = "--write-reference" in sys.argv
    import torch
    say("python", platform.python_version(), "| torch", torch.__version__, "|", platform.system())
    if write:
        os.environ["TBC_DEVICE"] = "cpu"
    else:
        if not torch.cuda.is_available():
            say("NO GPU: this PyTorch cannot see one (CPU-only build, or an old NVIDIA driver)"); return 1
        p = torch.cuda.get_device_properties(0); say("GPU:", p.name, "%.1f GB" % (p.total_memory / 1e9))
    os.environ["TBC_BUDGET"] = "1e9"      # all samples on both sides, whatever the speed
    import setup_offline
    setup_offline.fetch_model()
    import mace_model, structure_phonons as sp, structure_model as m
    sp.CACHE = os.path.join(HERE, "phonon_cache_" + ("cpu" if write else "gpu"))   # compute the phonons here too
    ref = {} if write else json.load(open(REF)); out, bad, t0 = {}, 0, time.time()
    for n in NAMES:
        d = os.path.join(HERE, "structures", n); t = time.time()
        if not write:
            torch.cuda.reset_peak_memory_stats()
        ctx = dict(id=n, left_cif=os.path.join(d, "left.cif"), right_cif=os.path.join(d, "right.cif"), heat_flow_axis="c", periodic_along_c=False)
        fails = mace_model._GPU["failures"]
        try:
            g = m.predict(os.path.join(d, "interface.cif"), TEMPS, ctx)
        except Exception:
            say(n, "CRASHED\n" + traceback.format_exc()); bad += 1; continue
        out[n] = g; s = "%-10s %4.0f s  G = %s" % (n, time.time() - t, ", ".join("%.4g" % x for x in g))
        if not write:
            dev = max(abs(a / b - 1) for a, b in zip(g, ref[n])); fell = mace_model._GPU["failures"] > fails
            ok = dev < 0.02 and not fell; bad += not ok
            s += "  largest difference from CPU %.2f%%  GPU memory %.1f GB  %s" % (100 * dev, torch.cuda.max_memory_allocated() / 1e9,
                 "OK" if ok else "FELL BACK TO CPU" if fell else "DIFFERENT")
        say(s)
    if write:
        json.dump(out, open(REF, "w"), indent=1)
    say("total %.0f s" % (time.time() - t0)); say("RESULT:", "ALL OK" if not bad else f"{bad} PROBLEM(S)")
    return int(bad > 0)


if __name__ == "__main__":
    if not sys.flags.utf8_mode:                              # Windows: read our data files as UTF-8
        sys.exit(subprocess.run([sys.executable, "-X", "utf8", os.path.abspath(__file__)] + sys.argv[1:]).returncode)
    sys.exit(main())
