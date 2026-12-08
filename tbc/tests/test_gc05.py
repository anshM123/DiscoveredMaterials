"""Tests of the Grand Challenge 05 structure-file adapter (gc05.py)."""
import os
import sys

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import gc05  # noqa: E402
from agf import oriented_unit  # noqa: E402


def _cif(atoms, path):
    a = atoms.copy()
    a.set_cell(np.diag(a.cell.lengths()) if np.allclose(a.cell.angles(), 90) else a.cell, scale_atoms=False)
    write(str(path), a, format="cif")
    return str(path)


@pytest.mark.parametrize("name,miller,normal", [("Si", "111", "111"), ("Si", "001", "100"),
                                               ("GaN", "0001", "0001")])
def test_identify_library_crystal(tmp_path, name, miller, normal):
    u = oriented_unit(name, miller)
    got = gc05.identify(_cif(u, tmp_path / f"{name}{miller}.cif"))
    assert (got[0], got[1]) == (name, normal)


@pytest.mark.parametrize("reps", [1, 2])
def test_identify_orthogonal_fcc111(tmp_path, reps):
    """Orthogonal Cu(111) cell as the harness supplies it (c = one or more ABC periods)."""
    from ase.build import fcc111
    u = fcc111("Cu", size=(1, 2, 3 * reps), a=3.61, orthogonal=True, periodic=True)
    got = gc05.identify(_cif(u, tmp_path / f"cu111_{reps}.cif"))
    assert (got[0], got[1]) == ("Cu", "111")


def _stack(tmp_path, swap=0, films=True):
    """Si(111) | H termination | molecular layer | Ni film | Au(111), laterally on the Si cell."""
    si = oriented_unit("Si", "111").repeat((2, 2, 2))
    au = oriented_unit("Au", "111")
    cell = si.cell.lengths()
    A = np.diag([cell[0], cell[1], 1.0])
    sy, pos = list(si.get_chemical_symbols()), list(si.positions)
    ztop = si.positions[:, 2].max()
    rng = np.random.default_rng(0)
    z = ztop
    if films:
        for x, y in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)]:   # H on top Si
            top = np.argmin([np.hypot(*(p[:2] - [x * cell[0], y * cell[1]])) + 10 * (ztop - p[2]) for p in si.positions])
            sy.append("H"); pos.append(si.positions[top] + [0, 0, 1.5])
        for k in range(24):                                                     # organic layer
            sy.append(["C", "C", "O", "H"][k % 4])
            pos.append([rng.random() * cell[0], rng.random() * cell[1], ztop + 3.5 + rng.random() * 8.0])
        for k in range(8):                                                      # Ni film
            sy.append("Ni"); pos.append([rng.random() * cell[0], rng.random() * cell[1], ztop + 13.5 + rng.random() * 2.0])
        z = ztop + 15.5
    aus = au.repeat((2, 2, 2))
    off = z + 2.5 - aus.positions[:, 2].min()
    for s, p in zip(aus.get_chemical_symbols(), aus.positions):
        sy.append(s); pos.append([p[0] % cell[0], p[1] % cell[1], p[2] + off])
    sy = np.array(sy); pos = np.array(pos)
    if swap:
        si_top = np.nonzero((sy == "Si") & (pos[:, 2] > ztop - 3))[0][:swap]
        au_bot = np.nonzero((sy == "Au") & (pos[:, 2] < off + 3))[0][:swap]
        sy[si_top], sy[au_bot] = "Au", "Si"
    at = Atoms(list(sy), positions=pos, cell=[cell[0], cell[1], pos[:, 2].max() + 10], pbc=True)
    files = dict(interface=_cif(at, tmp_path / "interface.cif"),
                 left=_cif(oriented_unit("Si", "111"), tmp_path / "left.cif"),
                 right=_cif(oriented_unit("Au", "111"), tmp_path / "right.cif"))
    return at, files


def test_interlayers_and_termination(tmp_path):
    at, _ = _stack(tmp_path)
    groups, term = gc05.interlayers(at, {"Si"}, {"Au"})
    assert [g["name"] for g in groups] == ["PMMA", "Ni"]
    assert term["left"] and not term["right"]
    assert 0.2e-9 < groups[1]["t_m"] < 0.8e-9


def test_intermixing(tmp_path):
    at, f = _stack(tmp_path, films=False)
    assert gc05.intermixing(at, {"Si"}, {"Au"}, f["left"], f["right"]) < 0.1
    at, f = _stack(tmp_path, swap=12, films=False)
    assert gc05.intermixing(at, {"Si"}, {"Au"}, f["left"], f["right"]) >= gc05.INTERMIXED_ML


def test_predict_end_to_end(tmp_path):
    _, f = _stack(tmp_path)
    ctx = dict(id="t", left_cif=f["left"], right_cif=f["right"], heat_flow_axis="c", periodic_along_c=False)
    G = gc05.predict(f["interface"], [2, 10, 20, 300, 1000], ctx)
    assert all(np.isfinite(g) and g > 0 for g in G)
    assert G[0] < G[1] < G[2] < G[3]
    assert 20 < G[3] < 400                     # a metal/polymer/semiconductor stack at 300 K
