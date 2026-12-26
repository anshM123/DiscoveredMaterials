"""Phonons of a crystal exactly as supplied in a structure file.

The file's lattice and atomic positions are kept (no relaxation): the harness's
crystals carry the lattice constants, and the strain, that they have in the
interface. Force constants: MACE-OMAT-0 finite displacements (phonopy).
Nothing is looked up by material name.

crystal(path) -> dict with, on the frequency grid phonons.W (SI units):
  M     spectral phonon flux along the file's c axis, sum_v |v_z| delta / 2V
  D     density of states per volume
  msd(T) mean-square displacement (A^2, 3D, averaged over atoms)
  n, rho, m_avg, vL, vT, imag (fraction of imaginary modes)
Cached in memory and, by content hash, in data/structure_phonons/.
"""
import hashlib, os, time, warnings
import numpy as np
from phonons import W, DW, NW, AMU, T_GRID

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "data", "structure_phonons")
SC_LEN = 10.0            # A: minimum supercell length along each primitive vector
Q_LEN = 110.0            # A: Born-von Karman length of the q-mesh
_MEM = {}
_CALC = {}


def mace(dtype="float64"):
    if dtype not in _CALC:
        from mace_model import calculator
        _CALC[dtype] = calculator(dtype)
    return _CALC[dtype]


def primitive(at):
    """Primitive cell in the file's Cartesian frame (strain kept)."""
    import spglib
    from ase import Atoms
    cell = (at.cell.array, at.get_scaled_positions(), at.numbers)
    best = at
    for sp in (1e-3, 1e-2, 5e-2):
        try:
            r = spglib.find_primitive(cell, symprec=sp)
            std = spglib.standardize_cell(cell, to_primitive=True, no_idealize=True, symprec=sp)
        except Exception:
            continue
        if r is None or std is None:
            continue
        lat, pos, num = std
        p = Atoms(numbers=num, cell=lat, scaled_positions=pos, pbc=True)
        if abs((p.get_volume() / len(p)) / (at.get_volume() / len(at)) - 1) < 1e-3 and len(p) < len(best):
            best = p
    # standardize_cell(no_idealize) keeps the orientation of the input
    from ase.geometry import minkowski_reduce
    c, _ = minkowski_reduce(best.cell.array)
    b = best.copy(); b.set_cell(c, scale_atoms=False); b.wrap()
    return b


def fingerprint(p, rc=6.0):
    """Cell-choice-independent description: sorted (distance, |dz|, Z_i Z_j) of all
    neighbours within rc, per atom of the primitive cell."""
    from ase.neighborlist import neighbor_list
    i, d, D, j = neighbor_list("idDj", p, rc)
    z = p.numbers
    k = np.round(np.stack([z[i] * 200.0 + z[j], d, np.abs(D[:, 2])], 1), 4)
    k = k[np.lexsort((np.round(k[:, 2], 1), np.round(k[:, 1], 1), k[:, 0]))]
    return np.concatenate([[len(p)], k.mean(0), (k[:, 1] ** 2).mean(keepdims=True), (k[:, 2] ** 2).mean(keepdims=True),
                           [len(k) / len(p)]])


def _find(form, fp, tol=4e-3):
    import glob
    for f in sorted(glob.glob(os.path.join(CACHE, form + "_*.npz"))):
        with np.load(f) as d:
            if d["fp"].shape == fp.shape and np.all(np.abs(d["fp"] - fp) <= tol * np.maximum(1.0, np.abs(fp))):
                return f
    return None


def crystal(path, verbose=True):
    from gc05 import read
    h = hashlib.sha1(open(path, "rb").read()).hexdigest()
    if h in _MEM:
        return _MEM[h]
    p = primitive(read(path))
    form, fp = p.get_chemical_formula(), fingerprint(p)
    out = _find(form, fp)
    if out is None:
        t = time.time(); r = _compute(p); r["fp"] = fp
        os.makedirs(CACHE, exist_ok=True); out = os.path.join(CACHE, f"{form}_{h[:12]}.npz")
        np.savez_compressed(out, **r)
        if verbose:
            print(f"[phonons] {os.path.basename(out)}: {len(p)} atoms/cell, {time.time() - t:.0f} s", flush=True)
    with np.load(out) as d:
        _MEM[h] = {k: d[k] for k in d.files}
    return _MEM[h]


def cut_coupling(ph, p):
    """Force-constant coupling across a plane normal to z, S(z0) = sum over pairs
    i below, j above of |Phi_ij|^2 per area (eV^2/A^4 per A^2): (minimum, mean) over z0."""
    fc = ph.force_constants; sc = ph.supercell; pr = ph.primitive
    pos, cell = sc.positions, sc.cell; inv = np.linalg.inv(cell)
    r = np.arange(-6, 7); I = np.array(np.meshgrid(r, r, r)).reshape(3, -1).T
    zz = np.abs((I @ p.cell.array)[:, 2]); zz = np.unique(np.round(zz[zz > 0.05], 3)); h = zz[0]
    grid = (np.arange(48) + 0.5) / 48 * h; S = np.zeros(48); area = p.get_volume() / h
    s2p = {a: k for k, a in enumerate(pr.p2s_map)}
    for a in pr.p2s_map:
        row = fc[s2p[a]] if fc.shape[0] == len(pr) else fc[a]
        dv = pos - pos[a]; f = dv @ inv; dv = (f - np.round(f)) @ cell
        w = (row ** 2).sum((1, 2)); ok = (dv[:, 2] > 1e-3) & (np.linalg.norm(dv, axis=1) < 6.5)
        za = pos[a, 2]
        for dz, x in zip(dv[ok, 2], w[ok]):
            # images za + k h below z0 with za + k h + dz above it
            S += x * (np.floor((grid - za) / h) - np.floor((grid - za - dz) / h))
    S /= area
    return float(S.min()), float(S.mean())


MAX_CELL = 150           # atoms: beyond this the solid is treated as disordered (Debye)


def _compute_disordered(p):
    """Solids without a small unit cell (glasses, polymers): Debye solid with the file's
    density and omega_D^2 = (5/3) <omega^2>, <omega^2> = Tr(Phi_ii / m)/3N from MACE."""
    from phonons import AMU as _A
    n = [max(1, int(np.ceil(9.0 / x))) for x in p.cell.lengths()]
    a = p.repeat(n) if len(p) * np.prod(n) <= 2500 else p.copy()
    a.calc = mace("float32"); rng = np.random.default_rng(0); m = a.get_masses()[:, None]; p0 = a.positions.copy(); v = []
    for _ in range(2):
        s = rng.choice([-1.0, 1.0], size=p0.shape); u = 0.02 * s / np.sqrt(m); f = []
        for sg in (1, -1):
            a.positions[:] = p0 + sg * u; f.append(a.get_forces())
        v.append(-(0.5 * (f[0] - f[1]) * s / np.sqrt(m)).mean() / 0.02)
    w2 = max(float(np.mean(v)), 1e-3) * 1.602176634e-19 / 1e-20 / _A
    n_at = len(p) / p.get_volume() * 1e30; mu = float(p.get_masses().mean())
    kD = (6 * np.pi ** 2 * n_at) ** (1 / 3); vD = np.sqrt(5 / 3 * w2) / kD
    from structure_model import debye_solid
    d = debye_solid(n_at, mu, vD, vD, "disordered")
    return dict(M=d.M, D=d.D, Smin=np.nan, Smean=np.nan, V=p.get_volume() * 1e-30, nat=len(p), n=n_at, rho=n_at * mu * _A,
                m_avg=mu, vL=vD, vT=vD, T=T_GRID, msd=d.msdT, imag=0.0, f_max=vD * kD / 2 / np.pi / 1e12)


def _compute(p):
    if len(p) > MAX_CELL:
        return _compute_disordered(p)
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    from ase import Atoms
    from phonons import sound_velocities
    L = p.cell.lengths()
    sc = np.maximum(1, np.ceil(SC_LEN / L).astype(int))
    u = PhonopyAtoms(symbols=p.get_chemical_symbols(), cell=p.cell.array, scaled_positions=p.get_scaled_positions())
    ph = Phonopy(u, supercell_matrix=np.diag(sc), primitive_matrix=np.eye(3), symprec=1e-3)
    ph.generate_displacements(distance=0.01)
    calc = mace(); ideal = ph.supercell
    f0 = Atoms(ideal.symbols, cell=ideal.cell, scaled_positions=ideal.scaled_positions, pbc=True)
    f0.calc = calc; f0 = f0.get_forces(); F = []
    for s in ph.supercells_with_displacements:
        a = Atoms(s.symbols, cell=s.cell, scaled_positions=s.scaled_positions, pbc=True); a.calc = calc
        f = a.get_forces() - f0; F.append(f - f.mean(0))
    ph.forces = F; ph.produce_force_constants(); ph.symmetrize_force_constants()
    mesh = np.clip(np.ceil(Q_LEN / L).astype(int), 4, 44)
    while np.prod(mesh) * len(p) > 1.6e5 and mesh.max() > 6:
        mesh = np.maximum(4, (mesh * 0.9).astype(int))
    ph.run_mesh(mesh, with_group_velocities=True, is_mesh_symmetry=False, is_gamma_center=False)
    md = ph.get_mesh_dict(); f, gv = md["frequencies"], md["group_velocities"] * 100.0
    V = p.get_volume() * 1e-30; nat = len(p); nq = len(f)
    w = 2 * np.pi * np.clip(f, 0, None) * 1e12
    idx = np.clip((w / DW).astype(int), 0, NW - 1); ok = (f > 1e-3).ravel()
    M = np.bincount(idx.ravel()[ok], weights=np.abs(gv[:, :, 2]).ravel()[ok], minlength=NW) / (2 * V * nq * DW)
    D = np.bincount(idx.ravel()[ok], minlength=NW) / (V * nq * DW)
    mass = float(p.get_masses().sum()) * AMU
    try:
        vL, vT = sound_velocities(ph)
    except Exception:
        vL = vT = np.nan
    # exact continuum limit below the mesh resolution
    if np.isfinite(vL) and np.isfinite(vT):
        qres = max(2 * np.pi / (l * m * 1e-10) for l, m in zip(L, mesh)); wb = 3 * vT * qres
        low = W < wb
        M = np.where(low, W ** 2 / (8 * np.pi ** 2) * (1 / vL ** 2 + 2 / vT ** 2), M)
        D = np.where(low, W ** 2 / (2 * np.pi ** 2) * (1 / vL ** 3 + 2 / vT ** 3), D)
    # <u^2>(T) from the spectrum (mass-averaged harmonic average, 3 directions)
    hbar, kB = 1.054571817e-34, 1.380649e-23
    m_avg = mass / nat; g = D * V / nat                      # modes per atom per w
    coth = 1 / np.tanh(np.clip(hbar * W[None] / (2 * kB * T_GRID[:, None]), 1e-9, 300))
    msd = (hbar / (2 * m_avg) * g[None] / W[None] * coth).sum(1) * DW * 1e20
    Smin, Smean = cut_coupling(ph, p)
    return dict(M=M, D=D, Smin=Smin, Smean=Smean, V=V, nat=nat, n=nat / V, rho=mass / V, m_avg=m_avg / AMU, vL=vL, vT=vT, T=T_GRID, msd=msd,
                imag=float((f < -0.1).mean()), f_max=float(f.max()))
