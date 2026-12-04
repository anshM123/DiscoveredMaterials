"""Python entry point for evaluation harnesses.

    from api import predict
    r = predict("AlN/0001", "GaN/0001", T=[100, 300, 700])
    r["rows"][1]["G"]          # MW m^-2 K^-1 at 300 K (measured convention)
    r["rows"][1]["G_elastic"]  # harmonic elastic part (compare with AGF/NEGF)

It runs exactly the command-line predictor (tbc.py --json), so a harness and
a person typing the command get identical numbers. Works offline once
setup_offline.py has been run.
"""
import json, os, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))


def predict(a, b, T=(300.0,), polycrystalline=False, no_eph=False, metal=None, agf=False, timeout=None):
    """G(T) of the interface a|b. `a`, `b`: library names with orientation
    ("Si/100", "diamond/111", "SiO2") or structure files ("path/x.cif:001").
    Returns the parsed --json output: {"interface", "bonding", "metals", "units", "rows": [...]}."""
    Ts = [float(t) for t in (T if hasattr(T, "__iter__") else [T])]
    if len(Ts) == 1:
        tspec = f"{Ts[0]:g}"
    else:
        steps = {round(Ts[i + 1] - Ts[i], 9) for i in range(len(Ts) - 1)}
        if len(steps) != 1:
            return {"interface": f"{a}|{b}", "rows": [r for t in Ts for r in predict(
                a, b, [t], polycrystalline, no_eph, metal, agf, timeout)["rows"]]}
        tspec = f"{Ts[0]:g}:{Ts[-1]:g}:{steps.pop():g}"
    cmd = [sys.executable, os.path.join(HERE, "tbc.py"), a, b, "--T", tspec, "--json"]
    if polycrystalline:
        cmd.append("--polycrystalline")
    if no_eph:
        cmd.append("--no-eph")
    if metal:
        cmd += ["--metal", metal]
    if agf:
        cmd.append("--agf")
    out = subprocess.run(cmd, capture_output=True, text=True, cwd=HERE, timeout=timeout)
    if out.returncode != 0:
        raise RuntimeError(f"tbc.py failed for {a}|{b}:\n{out.stderr[-3000:]}")
    i = out.stdout.find("{")
    return json.loads(out.stdout[i:])


if __name__ == "__main__":
    print(json.dumps(predict(*sys.argv[1:3], T=[float(x) for x in sys.argv[3:]] or [300.0]), indent=1))
