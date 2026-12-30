"""Tests of the structure-only model (entry 2). Fast: cached phonons, no MACE calls."""
import glob
import os
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.build import bulk

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import structure_model as m  # noqa: E402

SP = os.path.join(os.path.dirname(HERE), "data", "structure_phonons")


def solid(formula):
    for f in sorted(glob.glob(os.path.join(SP, formula + "_*.npz"))):
        d = dict(np.load(f))
        if "Mac" in d:
            return m.Solid(d, formula)
    pytest.skip("no cached phonons of " + formula)


def test_no_fitted_constants_used():
    src = open(os.path.join(os.path.dirname(HERE), "structure_model.py")).read()
    assert "params.json" not in src and "load_params" not in src


def test_coupling_limits():
    si, al = solid("Si2"), solid("Al")
    g = [m.Contact(si, al, S, None).G(300) for S in (1e-5, 1e-4, 0.1, 1.0, 1e3)]
    assert all(a < b for a, b in zip(g, g[1:]))                      # stronger bonds conduct better
    assert g[0] / g[1] == pytest.approx(0.1, rel=0.15)               # weak bonds: golden rule, G ~ S
    assert g[-1] == pytest.approx(m.Contact(si, al).G(300), rel=0.03)  # strong bonds: mismatch limit


def test_inelastic_channel_grows_with_temperature():
    si, al = solid("Si2"), solid("Al")
    e, i = m.Contact(si, al, 1.0, None), m.Contact(si, al, 1.0, (0.3, 0.8))
    r = [i.G(T) / e.G(T) for T in (100, 300, 700)]
    assert 1.0 <= r[0] < r[1] < r[2]


def test_reciprocity():
    si, al = solid("Si2"), solid("Al")
    assert m.Contact(si, al, 0.5, (0.1, 0.3)).G(400) == pytest.approx(m.Contact(al, si, 0.5, (0.1, 0.3)).G(400), rel=1e-6)


def test_electron_step():
    al, au_like, si = solid("Al"), solid("Al"), solid("Si2")
    for s in (al, au_like):
        s.metal = True
    step = lambda el, b, **k: m.ElectronPhonon([(el, None)], b, au_like, si, **k)
    G = 200e6
    # weakly coupled electrons (Au) cost conductance even at a bonded contact; strongly coupled ones (Ni) do not
    assert step("Au", 1.0).apply(G, 300) < 0.8 * G
    assert step("Ni", 1.0).apply(G, 300) == G
    # more bonding never lowers the result, which never exceeds the lattice conductance
    v = [step("Au", b).apply(G, 300) for b in (0.0, 0.5, 1.0, 1.2)]
    assert v[0] < v[1] < v[2] == v[3] <= G
    # a film of a strongly coupled metal takes the heat over from gold's electrons
    both = m.ElectronPhonon([("Ti", 5e-10), ("Au", None)], 0.0, au_like, si)
    assert both.series(300) < 0.5 * step("Au", 0.0).series(300)
    # weak contacts are not limited by the step
    assert step("Au", 1.0).apply(5e6, 300) == pytest.approx(5e6, rel=0.02)


def test_metal_detection_ignores_stray_atoms():
    assert m.is_metallic(["Ti"] * 128 + ["H"]) and not m.is_metallic(["Ti", "C"])


def _slab(n=6):
    return bulk("Si", "diamond", a=5.43, cubic=True).repeat((2, 2, n))


def test_segment_two_crystals_and_superlattice():
    a = _slab(); z = a.positions[:, 2]; s = np.array(a.get_chemical_symbols())
    ge = bulk("Ge", "diamond", a=5.43, cubic=True); si = bulk("Si", "diamond", a=5.43, cubic=True)
    b = a.copy(); y = s.copy(); y[z > 16] = "Ge"; b.set_chemical_symbols(list(y))
    assert [r[0] for r in m.segment(b, si, ge)[0]] == ["L", "R"]
    y = s.copy(); y[(z > 10.5) & (z < 21.5)] = "Ge"; b.set_chemical_symbols(list(y))
    assert [r[0] for r in m.segment(b, si, ge)[0]] == ["L", "R", "L"]
    assert [r[0] for r in m.segment(a, si, si)[0]] == ["L"]


def test_mixing_detected_only_when_mixed():
    a = _slab(); z = a.positions[:, 2]; y = np.where(z > 16, "Ge", "Si"); a.set_chemical_symbols(list(y))
    assert m.mixing(a, ({"Si"}, {"Ge"}), 16.0) is None
    q = np.nonzero(np.abs(z - 16) < 6)[0]; y[q] = np.random.default_rng(0).permutation(y[q]); a.set_chemical_symbols(list(y))
    t, gam, _ = m.mixing(a, ({"Si"}, {"Ge"}), 16.0)
    assert 3e-10 < t < 2e-9 and gam > 0.05


def test_series_form_is_the_random_phase_average_of_coupled_chains():
    """<t/(1+t/4)^2> (exact transmission of two coupled chains, 1 beyond t = 4) over
    exponentially distributed couplings equals the series form t/(1+t) within 0.02."""
    y = (np.arange(6000) + 0.5) / 200
    for t in (0.05, 0.3, 1.0, 3.0, 10.0, 50.0):
        x = t * y; f = np.where(x >= 4, 1.0, x / (1 + x / 4) ** 2)
        assert abs((np.exp(-y) * f).sum() / np.exp(-y).sum() - t / (1 + t)) < 0.02


def test_optical_modes_cost_quanta():
    si = solid("Si2")
    r = [si.G_reach(300, 6e13, lam) for lam in (0.0, 0.3, 1.0)]
    assert r[0] < r[1] < r[2] and r[2] == pytest.approx(si.G_rad(300), rel=0.03)


def test_gpu_out_of_memory_falls_back_to_cpu(monkeypatch):
    """The probe must finish on the CPU when the GPU runs out of memory."""
    import mace_model
    import structure_phonons as sp

    class Calc:
        def __init__(self, ok):
            self.ok = ok

        def get_forces(self, atoms=None):
            if not self.ok:
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return np.ones((len(atoms), 3))
    monkeypatch.setenv("TBC_DEVICE", "cuda")
    monkeypatch.setattr(mace_model, "_GPU", {"off": False, "failures": 0, "checked": True})
    monkeypatch.setattr(mace_model, "calculator", lambda dtype="float64", dispersion=False, no_u=False: Calc(True))
    key = ("float32", False); monkeypatch.setitem(sp._CALC, key, Calc(False))
    a = _slab(1); a.calc = sp._CALC[key]
    f = m.Probe(a)._forces(a, a.positions.copy())
    assert f.shape == (len(a), 3) and mace_model.device() == "cpu" and sp._CALC[key].ok


def test_pace_keeps_every_structure_answered():
    assert m.pace(0) == (12, True) and m.pace(2 * 3600) == (3, True) and m.pace(3 * 3600) == (1, True) and m.pace(3.7 * 3600) == (1, False)


def _samples(monkeypatch, budget, contacts, step):
    # two contacts probed one after the other on a clock that advances `step` s per force call
    from ase.build import bulk
    at = bulk("Al", cubic=True).repeat((2, 2, 6)); clock = [0.0]
    monkeypatch.setattr(m.time, "time", lambda: clock[0]); monkeypatch.setattr(m.sp, "mace", lambda *a: None)
    p = m.Probe(at, budget); p.contacts = contacts; calls = []

    def forces(a, pos):
        clock[0] += step; p.n += 1; return np.zeros_like(pos)
    p._forces = forces; amp = p._amplitude; p.n_amp = []

    def counted(*q):
        n0 = p.n; out = amp(*q); p.n_amp.append(p.n - n0); return out
    p._amplitude = counted; solid = type("S", (), dict(kD=1.5, msd=staticmethod(lambda T: 0.01)))()
    for z in (8.0, 16.0)[:contacts]:
        n0 = p.n; p.contact([z], solid, solid); calls.append(p.n - n0)
    return [(c - a - 6) / 6 for c, a in zip(calls, p.n_amp)], clock[0]   # without amplitude and rigid shifts


def test_samples_share_the_time_between_contacts(monkeypatch):
    assert _samples(monkeypatch, 450, 2, 0.1)[0] == [12, 12]  # fast: all samples
    (a, b), t = _samples(monkeypatch, 450, 2, 4.0)           # slow: neither contact is starved
    assert 3 <= a < 12 and 3 <= b < 12 and abs(a - b) <= 3 and t < 600
    n, t = _samples(monkeypatch, 450, 1, 20.0)               # large cell on a slow CPU: inside 900 s
    assert n[0] >= 1 and t < 800


def test_long_waves_cross_weak_contacts():
    """Bonds act together on a long wave: at 5-15 K even a van der Waals contact approaches
    the mismatch limit; at 300 K it stays the bottleneck."""
    si, al = solid("Si2"), solid("Al"); K = (4e19, 1e19)
    free, weak, alone = m.Contact(si, al), m.Contact(si, al, 1e-3, None, K=K), m.Contact(si, al, 1e-3, None)
    lowest = weak.Mel[0] / free.Mel[0]
    assert lowest > 0.9 and alone.Mel[0] / free.Mel[0] < 0.5
    assert alone.G(300) < weak.G(300) < 0.3 * free.G(300)


def test_any_gpu_error_falls_back_to_the_cpu(monkeypatch):
    """A GPU that fails is dropped for the structure at hand, retried for the next one, and
    given up after three failures; the answer then comes from the CPU."""
    import mace_model as mm
    monkeypatch.setattr(mm, "_GPU", {"off": False, "failures": 0, "checked": False}); monkeypatch.setenv("TBC_DEVICE", "cuda")
    used = []
    def fake(cif, T, context, last=True):
        used.append((mm.device(), last))
        if mm.device() == "cuda":
            raise RuntimeError("CUDA error: no kernel image is available")
        return [1.0]
    monkeypatch.setattr(m, "_predict", fake)
    assert [m.predict("x", [300], {}) for _ in range(5)] == [[1.0]] * 5
    assert used == [("cuda", False), ("cpu", True)] * 3 + [("cpu", True)] * 2


def _superlattice(n, reps, a=5.54):
    from ase import Atoms
    si, ge = (bulk(x, "diamond", a=a, cubic=True) for x in ("Si", "Ge"))
    out, h = Atoms(cell=[a, a, 1], pbc=True), 0.0
    for _ in range(reps):
        for c in (si, ge):
            b = c.repeat((1, 1, n)); b.positions[:, 2] += h; h += b.cell[2, 2]; out += b
    out.set_cell([a, a, h]); return out, si, ge


def test_sharp_superlattice_is_not_a_mixed_zone():
    at, si, ge = _superlattice(1, 4); runs, _ = m.segment(at, si, ge); z = at.positions[:, 2]
    assert [r[0] for r in runs] == ["L", "R"] * 4
    for a, b in zip(runs[:-1], runs[1:]):
        els = ({"Si"}, {"Ge"}) if a[0] == "L" else ({"Ge"}, {"Si"})
        p = m.contact_planes(z, np.array(at.get_chemical_symbols()), a, b, *els)
        assert m.mixing(at, els, p[len(p) // 2], zlo=a[1], zhi=b[2]) is None


def test_layers_one_cell_thin_are_found():
    from ase import Atoms
    a = 4.22; lo, hi = (bulk(x, "rocksalt", a=a, cubic=True) for x in ("MgO", "TiN"))
    up = hi.copy(); up.positions[:, 2] += a; at = Atoms(cell=[a, a, 2 * a], pbc=True) + lo + up
    assert [r[0] for r in m.segment(at, lo, hi)[0]] == ["L", "R"]


def test_sheet_stack_reproduces_graphite_sound():
    d, n2 = 3.35e-10, 3.82e19; T = 2 * np.pi * 1e12
    s = m.sheet_solid(n2, n2 * 12.011 * m.AMU, d, 37e9 / d, 4.5e9 / d, (20 * T) ** 2, (35 * T) ** 2, 12.011, "graphite")
    assert abs(s.vL / 4140 - 1) < 0.05 and abs(s.vT / 1410 - 1) < 0.05      # sqrt(C33/rho), sqrt(C44/rho)
    assert np.all(s.M >= 0) and 0.8 < s.D.sum() * m.DW / (3 * s.n) < 1.01


def _turned_silicon(gap=1.9):
    """Silicon (100) twist boundary: two crystals turned by +-26.6 degrees."""
    from ase.build import make_supercell
    def turn(s):
        b = make_supercell(bulk("Si", "diamond", a=5.431, cubic=True), [[2, s, 0], [-s, 2, 0], [0, 0, 1]])
        f = b.get_scaled_positions(); b.set_cell(np.diag(b.cell.lengths())); b.set_scaled_positions(f); b.wrap(); return b
    l, r = turn(1), turn(-1); a, b = l.repeat((1, 1, 3)), r.repeat((1, 1, 3))
    b.positions[:, 2] += a.positions[:, 2].max() + gap - b.positions[:, 2].min()
    at = a + b; at.set_cell([*l.cell.lengths()[:2], at.positions[:, 2].max() + 20]); return at, l, r


def test_grain_boundary_is_an_interface():
    at, l, r = _turned_silicon(); runs, _ = m.segment(at, l, r)
    assert [x[0] for x in runs] == ["L", "R"] and abs(runs[0][2] - 16) < 2.5


def test_perfect_crystal_has_no_interface_and_alloy_scatters():
    si = bulk("Si", "diamond", a=5.431, cubic=True); at = si.repeat((2, 2, 4)); at.info["periodic"] = True
    assert [x[0] for x in m.segment(at, si, si)[0]] == ["L"] and m.alloying(at, si) is None
    s = at.get_chemical_symbols(); k = np.random.default_rng(0).choice(len(s), 13, replace=False)
    for i in k:
        s[i] = "Ge"
    at.set_chemical_symbols(s); t, g = m.alloying(at, si); x = 13 / len(s); d = 72.63 - 28.085
    assert abs(g / (x * (1 - x) * (d / (28.085 + x * d)) ** 2) - 1) < 1e-3 and abs(t * 1e10 - 21.7) < 0.1


def test_coherent_flux_is_bounded_by_the_diffuse_limit(monkeypatch):
    """k_par conserved: at most the ordinary diffuse mismatch, equal to it if nothing depends on k."""
    r = np.random.default_rng(0); A, B = r.random((25, 40)), r.random((25, 40)); out = {}
    monkeypatch.setattr(m.sp, "plane_vectors", lambda c: None); monkeypatch.setattr(m.sp, "channels", lambda d, pl: (d["M"], None))
    f = m.sp.coherent_flux(dict(cell=0, M=A), dict(cell=0, M=B)); a, b = A.mean(0), B.mean(0)
    assert np.all(f <= a * b / (a + b) + 1e-12)
    flat = m.sp.coherent_flux(dict(cell=0, M=np.ones((25, 40))), dict(cell=0, M=3 * np.ones((25, 40)))); assert np.allclose(flat, 0.75)


def test_conducting_compounds():
    yes, no = (["Al"], ["Ti", "N"], ["Co", "Si"], ["Ti", "C"], ["Cu"]), (["Al", "N"], ["Si"], ["Mg", "O"], ["Ti", "O"], ["Mo", "S"], ["Si", "C"], ["C"])
    assert all(map(m.conducts, yes)) and not any(map(m.conducts, no))


def test_single_graphene_sheet_is_a_layer():
    """Also between crystals that contain carbon themselves; graphite's own sheets are not."""
    from ase import Atoms
    a, b = 2.522, 1.456; g = Atoms("C4", positions=[(0, 0, 0), (0, b, 0), (a / 2, 1.5 * b, 0), (a / 2, 2.5 * b, 0)], cell=[a, 3 * b, 3.35], pbc=True)
    lo, hi = (bulk(x, "diamond", a=3.567, cubic=True).repeat((3, 3, 2)) if x == "C" else bulk(x, "fcc", a=3.567, cubic=True).repeat((3, 3, 2)) for x in ("C", "Cu"))
    s = g.repeat((4, 2, 1)); s.set_cell([10.701, 10.701, 3.35], scale_atoms=True); s = s[s.positions[:, 2] < 1]
    s.positions[:, 2] += lo.positions[:, 2].max() + 3.2; up = hi.copy(); up.positions[:, 2] += s.positions[:, 2].max() + 3.1
    at = lo + s + up; at.set_cell([10.701, 10.701, up.positions[:, 2].max() + 20])
    assert [r[0] for r in m.segment(at, bulk("C", "diamond", a=3.567, cubic=True), bulk("Cu", "fcc", a=3.567, cubic=True))[0]] == ["L", "M", "R"]
    assert m.free_sheets(g.repeat((3, 3, 2))).all() and not m.free_sheets(lo).any()


def _slab_with_glass(t):
    """Si crystal whose middle t Angstrom are strongly displaced."""
    from ase.build import bulk
    a = bulk("Si", cubic=True).repeat((3, 3, 7)); z = a.positions[:, 2]; mid = z.mean()
    q = np.abs(z - mid) < t / 2; a.positions[q] += np.random.default_rng(0).normal(size=(q.sum(), 3)) * 0.45
    return a


def test_glass_is_told_from_crystal():
    a = _slab_with_glass(0.0); every = np.arange(len(a))
    assert np.median(m.disorder(a, every)) < 0.5 * m.GLASS
    z = a.positions[:, 2]
    assert m.glassy_part(a, z.min(), z.max(), {"Si"}) == 0.0
    b = _slab_with_glass(12.0); t = m.glassy_part(b, z.min(), z.max(), {"Si"}) * 1e10
    assert 8.0 < t < 16.0


def test_glass_adds_its_full_thickness_and_molecules_do_not():
    s = m.debye_solid(5e28, 28.0, 8000.0, 5000.0, "a"); f = m.debye_solid(6e28, 20.0, 5000.0, 4000.0, "film")
    c = [m.Contact(s, f), m.Contact(f, s)]
    for x in (s, f):
        x.metal = False; x.element = "Si"
    f.disordered = False; f.molecular = False; R = lambda: 1 / m.conductance(s, s, [s, f, s], [20.0, 10.0, 20.0], c, 300.0)
    r0 = R(); f.disordered = True; r1 = R(); f.molecular = True; r2 = R()
    assert abs((r1 - r0) * m.k_min(f, 300.0) - 1e-9) < 1e-12 and r2 == r0
    g = m.Contact(s, s, glass=[(2e-9, s)])
    assert abs((1 / g.G(300.0) - 1 / m.Contact(s, s).G(300.0)) * m.k_min(s, 300.0) - 2e-9) < 1e-12


def _coherent_stack(parts):
    out, z = None, 10.0
    for p, n in parts:
        q = p.repeat((3, 2, n)); q.positions[:, 2] += z; z += q.cell[2, 2]; out = q if out is None else out + q
    c = parts[0][0].repeat((3, 2, 1)).cell.array.copy(); c[2] = [0, 0, z + 10]; out.set_cell(c); out.pbc = True
    out.info["periodic"] = False
    return out


def test_ordered_compound_of_shared_elements_is_a_layer_and_an_alloy_is_not():
    from ase.build import make_supercell
    def wz(x, y, c):
        a = make_supercell(bulk(x + y, "wurtzite", a=3.15, c=c), [[1, 0, 0], [1, 2, 0], [0, 0, 1]]); a.wrap(); return a
    ga, al = wz("Ga", "N", 5.21), wz("Al", "N", 4.95)
    metal = bulk("Al", cubic=True); metal.set_cell([ga.cell[0, 0], ga.cell[1, 1], 4.05], scale_atoms=True)
    kinds = lambda a, r: [str(x[0]) for x in m.segment(a, ga, r)[0]]
    assert kinds(_coherent_stack([(ga, 4), (al, 3), (metal, 4)]), metal) == ["L", "M", "R"]
    mid = wz("Ga", "N", 5.08); s = _coherent_stack([(ga, 4), (mid, 3), (al, 4)]); z = s.positions[:, 2]
    q = np.nonzero((z > 10 + 4 * 5.21 - 0.3) & (z < 10 + 4 * 5.21 + 3 * 5.08) & (s.numbers == 31))[0]
    s.numbers[np.random.default_rng(0).permutation(q)[:len(q) // 2]] = 13
    assert kinds(s, al) == ["L", "R"]
    # the same alloy zone, glassy: it is charged as a glass, the crystalline alloy is not
    zone = lambda a: m.mixing(a, ({"Ga", "N"}, {"Al", "N"}), 10 + 4 * 5.21 + 1.5 * 5.08)
    assert zone(s) is not None and not zone(s)[2]
    w = (z > 10 + 4 * 5.21) & (z < 10 + 4 * 5.21 + 3 * 5.08)
    s.positions[w] += np.random.default_rng(1).normal(size=(w.sum(), 3)) * 0.2
    assert zone(s)[2]


def test_pure_film_of_a_shared_element_is_a_layer():
    """Ti between TiC and diamond, Al between AlN and Si: the film holds no foreign element, and
    its plane next to the other crystal bonds to it."""
    tic = bulk("TiC", "rocksalt", a=4.33, cubic=True)
    c = bulk("C", cubic=True); c.set_cell([4.33, 4.33, 3.567], scale_atoms=True)
    ti = bulk("Ti", "fcc", a=4.1, cubic=True); ti.set_cell([4.33, 4.33, 4.1], scale_atoms=True)
    kinds = lambda a, l, r: [str(x[0]) for x in m.segment(a, l, r)[0]]
    s = _coherent_stack([(tic, 4), (ti, 3), (c, 5)])
    assert kinds(s, tic, c) == ["L", "M", "R"]
    assert kinds(_coherent_stack([(c, 5), (ti, 3), (tic, 4)]), c, tic) == ["L", "M", "R"]
    assert kinds(_coherent_stack([(tic, 4), (c, 5)]), tic, c) == ["L", "R"]
    # the element is one of the two crystals itself: part of that crystal, not a layer
    assert kinds(_coherent_stack([(tic, 4), (ti, 4)]), tic, ti) == ["L", "R"]


def _sic(stacking):
    """SiC from its stacking sequence of Si-C bilayers."""
    a, h = 3.08, 2.518; at = {"A": (0, 0), "B": (a / 2, a / 12 ** 0.5), "C": (0, a / 3 ** 0.5)}; p, e = [], []
    for k, s in enumerate(stacking):
        for el, dz in (("Si", 0.0), ("C", 1.888)):
            for x, y in ((0, 0), (a / 2, a * 3 ** 0.5 / 2)):
                p.append((x + at[s][0], y + at[s][1], k * h + dz)); e.append(el)
    s = Atoms(e, positions=p, cell=[a, a * 3 ** 0.5, len(stacking) * h], pbc=True); s.wrap(); return s


def test_polytypes_are_two_crystals():
    c3, h4 = "ABC", "ABCB"
    for l, r in ((c3, h4), (h4, c3)):
        s = _coherent_stack([(_sic(l * (12 // len(l))), 1), (_sic(r * (12 // len(r))), 1)])
        s.positions += np.random.default_rng(0).normal(size=s.positions.shape) * 0.02
        fin = m.segment(s, _sic(l), _sic(r))[0]
        assert [str(x[0]) for x in fin] == ["L", "R"] \
            and abs(fin[0][2] - (10 + 12 * 2.518)) < 7   # the last planes of 4H fit both crystals


def test_stacked_films_are_separate_layers():
    """TiC | Ti between diamond and Cu, oxide | Ti: two films; one compound stays one."""
    def cube(name, st, a, c=None):
        q = bulk(name, st, a=a, cubic=True); q.set_cell([4.0, 4.0, c or a], scale_atoms=True); return q
    dia, tic, ti, cu = cube("C", "diamond", 3.567), cube("TiC", "rocksalt", 4.33), cube("Ti", "fcc", 4.1), cube("Cu", "fcc", 3.61)
    mgo, si = cube("MgO", "rocksalt", 4.2), cube("Si", "diamond", 5.43)
    kinds = lambda parts, l, r: [str(x[0]) for x in m.segment(_coherent_stack(parts), l, r)[0]]
    assert kinds([(dia, 5), (tic, 2), (ti, 2), (cu, 4)], dia, cu) == ["L", "M", "M", "R"]
    assert kinds([(si, 4), (mgo, 2), (ti, 2), (cu, 4)], si, cu) == ["L", "M", "M", "R"]
    assert kinds([(si, 4), (mgo, 3), (cu, 4)], si, cu) == ["L", "M", "R"]
    assert kinds([(dia, 5), (tic, 3), (cu, 4)], dia, cu) == ["L", "M", "R"]


def test_metals_exchange_heat_through_electrons():
    """Metal pairs carry GW m^-2 K^-1, growing with T, also where no electronic data are tabulated."""
    import types
    import structure_model as m
    mk = lambda x, n: types.SimpleNamespace(element=x, n=n, name=x)
    Al, Cu, Fe, Sn = mk("Al", 6.02e28), mk("Cu", 8.49e28), mk("Fe", 8.5e28), mk("Sn", 3.7e28)
    G = lambda a, b, T: m.conductance(a, b, [a, b], [10, 10], [None], T)
    assert abs(G(Al, Cu, 300) / 7.3e9 - 1) < 0.03
    for X in (Fe, Sn):
        assert 4e9 < G(Al, X, 300) < 1e10 and abs(G(Al, X, 300) / G(Al, X, 100) - 3) < 1e-6
        assert G(Al, X, 300) == G(X, Al, 300)
    assert G(Cu, Cu, 300) > G(Al, Cu, 300)


def test_voids_reduce_the_touching_area():
    """A contact open on half of the area counts as half; single vacancies and gaps of weak contacts do not."""
    import numpy as np
    from ase.build import bulk
    import structure_model as m
    al = bulk("Al", "fcc", a=4.05, cubic=True).repeat((4, 4, 10)); al.positions[:, 2] += 10; al.set_cell([16.2, 16.2, 61]); zc = 30.0
    al.info["periodic"] = False
    z = al.positions[:, 2]
    assert m.touching(al, zc) == 1.0
    assert m.touching(al[np.arange(len(al)) != int(np.argmin(np.linalg.norm(al.positions - [8, 8, 30], axis=1)))], zc) == 1.0
    apart = al.copy(); apart.positions[z > zc, 2] += 1.2
    assert m.touching(apart, zc) == 1.0
    hole = al[~((np.abs(z - zc) < 4) & (al.positions[:, 0] < 8.0))]
    assert 0.4 < m.touching(hole, zc) < 0.65


def test_touching_area_scales_the_contact():
    """Patches of a strong contact conduct in proportion to their area; S is counted per touching area."""
    import types
    import numpy as np
    import structure_model as m
    s = m.debye_solid(6e28, 27.0, 6400.0, 3100.0, "a"); t = m.debye_solid(5e28, 28.0, 8400.0, 5800.0, "b")
    full = m.Contact(s, t, 2.0, (0.4, 1.0)); half = m.Contact(s, t, 1.0, (0.2, 0.5), area=0.5)
    for T in (100, 300, 700):
        assert abs(half.G(T) / full.G(T) - 0.5) < 1e-6


def test_slab_across_the_cell_boundary_is_put_back():
    """The same slab written across the c boundary is one slab; a slab inside the cell is not touched."""
    import numpy as np
    from ase.build import bulk
    import structure_model as m
    a = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 8)); a.positions[:, 2] += 10; a.set_cell([8.1, 8.1, 60]); a.pbc = True
    assert m.unwrap_slab(a) is a
    b = a.copy(); b.positions[:, 2] += 25; b.wrap()
    assert np.ptp(b.positions[:, 2]) > 50
    c = m.unwrap_slab(b)
    assert abs(np.ptp(c.positions[:, 2]) - np.ptp(a.positions[:, 2])) < 1e-6
    assert np.allclose(np.sort(np.diff(np.unique(c.positions[:, 2].round(4)))), np.sort(np.diff(np.unique(a.positions[:, 2].round(4)))), atol=1e-3)
    full = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 8))
    assert m.unwrap_slab(full) is full


def test_repeating_cell_may_start_anywhere():
    """A two-layer repeating cell has the same layers wherever the file starts along c."""
    import numpy as np
    from ase.build import bulk
    import structure_model as m
    si, ge = (bulk(e, "diamond", a=5.5, cubic=True) for e in ("Si", "Ge"))
    a = si.repeat((2, 2, 2)); g = ge.repeat((2, 2, 2)); g.positions[:, 2] += 11.0; a += g; a.set_cell([11, 11, 22]); a.pbc = True
    want = None
    for x in (0.0, 0.13, 0.4, 0.5, 0.87):
        b = a.copy(); b.positions[:, 2] += 22 * x; b.wrap(); b.info["periodic"] = True
        c, runs, _ = m.start_at_left(b, si, ge); got = [(r[0], len(r[3])) for r in runs]
        want = want or got
        assert got == want and [k for k, _ in got] == ["L", "R"] and len(c) == len(a)


def test_separated_solids_do_not_conduct():
    """Beyond the range of the bonds only a negligible van der Waals coupling is left, for metals too; a cracked layer is two."""
    import numpy as np
    from ase.build import bulk
    import structure_model as m
    s = m.debye_solid(6e28, 27.0, 6400.0, 3100.0, "a"); t = m.debye_solid(5e28, 28.0, 8400.0, 5800.0, "b")
    g = [m.apart(s, t, d).G(300) for d in (5.5, 7.0, 12.0)]
    assert 0 < g[2] < g[1] < g[0] < 1e3 and np.isfinite(g).all()          # W/m^2K: below 0.001 MW
    assert m.conductance(s, t, [s, t], [10, 10], [m.apart(s, t, 6.0)], 300) < 1e3
    a = bulk("Al", "fcc", a=4.05, cubic=True).repeat((2, 2, 8)); a.positions[:, 2] += 10; a.set_cell([8.1, 8.1, 60]); z = a.positions[:, 2]
    run = lambda x: [["L", x.positions[:, 2].min(), x.positions[:, 2].max(), np.arange(len(x))]]
    assert len(m.split_open(a, run(a))) == 1
    a.positions[z > 26, 2] += 6; r = m.split_open(a, run(a))
    assert len(r) == 2 and len(r[0][3]) + len(r[1][3]) == len(a) and r[1][1] - r[0][2] > 5


def test_small_molecules_are_told_from_networks_and_chains():
    """Separate molecules move as rigid bodies; a sheet or network that repeats through the cell is none."""
    import numpy as np
    from ase import Atoms
    from ase.build import bulk, graphene, molecule
    import structure_model as m
    w = Atoms(cell=[12, 12, 30], pbc=True)
    for x in (0.1, 4, 8):
        for y in (0.1, 4, 8):
            o = molecule("H2O"); o.translate([x, y, 10]); w += o
    w.wrap(); got = m.molecules(w, np.arange(len(w)))
    assert len(got) == 9 and all(len(g) == 3 for g in got)
    g = graphene(size=(4, 4, 1), vacuum=10); g.pbc = True
    assert m.molecules(g, np.arange(len(g))) is None
    c = bulk("SiC", "zincblende", a=4.36, cubic=True).repeat((2, 2, 1))
    assert m.molecules(c, np.arange(len(c))) is None


def test_rigid_molecule_coupling_sums_over_its_atoms():
    """Two atoms of one molecule, each tied to its own atom above: moving together, the pushes on one body add up."""
    import numpy as np
    from ase import Atoms
    import structure_model as m
    a = Atoms("O2Si2", positions=[[1, 1, 10], [2.2, 1, 10], [1, 1, 12], [2.2, 1, 12]], cell=[12, 12, 30], pbc=True); a.info["periodic"] = False
    k = 2.0; s = m.debye_solid(6e28, 27.0, 6400.0, 3100.0, "a")

    class P(m.Probe):
        def crop(self, lo, hi, pad=9.0):
            return self.at.copy(), False

        def _forces(self, x, pos):
            u = pos - self.at.positions; f = np.zeros_like(u); f[2:] = -k * (u[2:] - u[:2]); f[:2] = -f[2:]; return f

        def _amplitude(self, x, p0, zc):
            return np.ones(len(x))
    keep = m.sp.mace; m.sp.mace = lambda *_: None
    try:
        for tag, want in ((None, 2 * 3 * k ** 2), ([0, 0, -1, -1], 2 * 3 * k ** 2), ([0, 0, 1, 1], 3 * (2 * k) ** 2)):
            b = a.copy(); b.info["periodic"] = False
            if tag:
                b.set_array("mol", np.array(tag))
            _, S, _, _ = P(b).contact([11.0], s, s)
            assert abs(S * 144 - want) < 1e-3 * want
    finally:
        m.sp.mace = keep


def _metal(element, n, composition=None):
    s = m.debye_solid(n, 60.0, 5000.0, 2800.0, element)
    s.metal, s.element, s.disordered = True, element, False
    if composition:
        s.composition = composition
    return s


def test_metal_joined_to_its_own_compound_has_a_contact():
    al, nial, cu = _metal("Al", 6.0e28), _metal("Al", 8.4e28, {"Al": 0.5, "Ni": 0.5}), _metal("Cu", 8.5e28)
    g = lambda a, b: m.conductance(a, b, [a, b], [20.0, 20.0], [None], 300.0)
    assert g(al, al) == pytest.approx(m.electron_flux(al, 300.0) / 4)       # same metal: no contact
    assert g(al, nial) < 0.8 * g(al, al)                                     # its compound: a contact
    assert 2e9 < g(al, cu) < 2e10                                            # Al/Cu: about 4e9 measured


def test_slow_crystal_gets_a_stand_in_that_is_not_stored(tmp_path, monkeypatch):
    from ase.build import bulk
    from ase.calculators.emt import EMT
    from ase.io import write
    import structure_phonons as sp
    monkeypatch.setattr(sp, "CACHE", str(tmp_path / "cache")); monkeypatch.setattr(sp, "_MEM", {})
    monkeypatch.setattr(sp, "mace", lambda dtype="float64": EMT()); monkeypatch.setattr(sp, "SLOW", 0.0)
    a = bulk("Cu", cubic=True).repeat((2, 2, 2)); a.symbols[[0, 5, 11, 18, 26]] = "Au"; a.rattle(0.02, seed=1)
    f = str(tmp_path / "alloy.cif"); write(f, a); d = sp.crystal(f)
    assert d["stand_in"] and np.isfinite(d["M"]).all() and d["vL"] > 0
    assert sp.with_fc(f) is None and not list(tmp_path.glob("cache/*.npz"))


def test_no_hubbard_u_mix():
    """A +U metal together with O or F uses the model trained without +U; everything else keeps MACE-OMAT-0."""
    from mace_model import mixed_u
    assert mixed_u(["Ni", "C", "O"]) and mixed_u(["Cr", "Al", "O"]) and mixed_u(["W", "F"])
    assert not mixed_u(["Ni", "Si"]) and not mixed_u(["Al", "O"]) and not mixed_u(["Ti", "O"]) and not mixed_u([])
