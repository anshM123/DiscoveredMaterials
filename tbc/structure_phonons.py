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


def mace(dtype="float64", symbols=()):
    """Calculator for a cell with these elements (see mace_model.mixed_u)."""
    from mace_model import calculator, mixed_u
    key = (dtype, mixed_u(symbols))
    if key not in _CALC:
        _CALC[key] = calculator(dtype, no_u=key[1])
    return _CALC[key]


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
            if "Mac" in d.files and d["fp"].shape == fp.shape and np.all(np.abs(d["fp"] - fp) <= tol * np.maximum(1.0, np.abs(fp))):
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
        if r.get("stand_in"):                                # for lack of time: not stored
            _MEM[h] = r; return r
        os.makedirs(CACHE, exist_ok=True); out = os.path.join(CACHE, f"{form}_{h[:12]}.npz")
        np.savez_compressed(out, **r)
        if verbose:
            print(f"[phonons] {os.path.basename(out)}: {len(p)} atoms/cell, {time.time() - t:.0f} s", flush=True)
    with np.load(out) as d:
        _MEM[h] = {k: d[k] for k in d.files}
    return _MEM[h]


def with_fc(path):
    """crystal(path) in the file's own frame with force constants (None for disordered)."""
    from gc05 import read
    p = primitive(read(path))
    if len(p) > MAX_CELL:
        return None
    d = crystal(path)
    if "fc" in d and np.allclose(d["cell"], p.cell.array, atol=0.02):
        return d
    if d.get("stand_in"):                                    # no time for the full crystal
        return None
    r = _compute(p); r["fp"] = d["fp"]; return None if r.get("stand_in") else r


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
SLOW = 300.0             # s: crystals whose displacements would take longer on this machine as well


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
    todo = ph.supercells_with_displacements; t0 = time.time()
    for k, s in enumerate(todo):
        if k == 3 and (time.time() - t0) / 3 * len(todo) > SLOW:      # e.g. a random alloy on a slow CPU: the harness
            print(f"[phonons] {len(p)} atoms/cell, {len(todo)} displacements: too slow here, Debye solid instead", flush=True)
            return dict(_compute_disordered(p), stand_in=True)        # stops a structure after 900 s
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
    ac = ok.reshape(f.shape) & (np.argsort(np.argsort(f, axis=1), axis=1) < 3)        # three lowest branches
    Mac = np.bincount(idx[ac], weights=np.abs(gv[:, :, 2])[ac], minlength=NW) / (2 * V * nq * DW)
    mass = float(p.get_masses().sum()) * AMU
    try:
        vL, vT = sound_velocities(ph)
    except Exception:
        vL = vT = np.nan
    if not (np.isfinite(vL) and np.isfinite(vT) and vL > 0 and vT > 0):
        # soft crystal (e.g. a cubic perovskite, unstable without thermal motion): the Debye
        # sound velocity that gives the stable modes of the three lowest branches their
        # mean square frequency, w_D^2 = (5/3)<w^2>
        lowest = np.sort(np.abs(f), axis=1)[:, :3]; w2 = np.mean((2 * np.pi * 1e12 * lowest[lowest > 1e-3]) ** 2)
        vL = vT = float(np.sqrt(5 / 3 * w2) / (6 * np.pi ** 2 / V) ** (1 / 3))
    # exact continuum limit below the mesh resolution
    if np.isfinite(vL) and np.isfinite(vT):
        qres = max(2 * np.pi / (l * m * 1e-10) for l, m in zip(L, mesh)); wb = 3 * vT * qres
        low = W < wb
        M = np.where(low, W ** 2 / (8 * np.pi ** 2) * (1 / vL ** 2 + 2 / vT ** 2), M)
        D = np.where(low, W ** 2 / (2 * np.pi ** 2) * (1 / vL ** 3 + 2 / vT ** 3), D)
        Mac = np.where(low, M, Mac)
    # <u^2>(T) from the spectrum (mass-averaged harmonic average, 3 directions)
    hbar, kB = 1.054571817e-34, 1.380649e-23
    m_avg = mass / nat; g = D * V / nat                      # modes per atom per w
    coth = 1 / np.tanh(np.clip(hbar * W[None] / (2 * kB * T_GRID[:, None]), 1e-9, 300))
    msd = (hbar / (2 * m_avg) * g[None] / W[None] * coth).sum(1) * DW * 1e20
    Smin, Smean = cut_coupling(ph, p)
    return dict(Mac=Mac, fc=ph.force_constants.astype(np.float32), sc=sc, cell=p.cell.array, pos=p.get_scaled_positions(), Z=p.numbers, M=M, D=D, Smin=Smin, Smean=Smean, V=V, nat=nat, n=nat / V, rho=mass / V, m_avg=m_avg / AMU, vL=vL, vT=vT, T=T_GRID, msd=msd,
                imag=float((f < -0.1).mean()), f_max=float(f.max()))


# ------------------------------------------------------------------ k_par-resolved channels
def plane_vectors(cell, tol=0.03):
    """Shortest two independent in-plane (z = 0) lattice vectors (xy, A); None if absent."""
    r = np.arange(-6, 7); I = np.array(np.meshgrid(r, r, r)).reshape(3, -1).T
    v = I @ np.asarray(cell); v = v[(np.abs(v[:, 2]) < tol) & (np.linalg.norm(v, axis=1) > 0.5)][:, :2]
    if not len(v):
        return None
    v = v[np.lexsort((np.round(v[:, 1], 2), np.round(v[:, 0], 2), np.round(np.linalg.norm(v, axis=1), 2)))]
    for w in v[1:]:
        if abs(v[0][0] * w[1] - v[0][1] * w[0]) > 0.2 * np.linalg.norm(v[0]) * np.linalg.norm(w):
            return np.array([v[0], w])
    return None


def same_plane(c1, c2, tol=0.05):
    """True if both crystals have the same in-plane Bravais lattice (a coherent interface:
    every lattice vector of one is a lattice vector of the other)."""
    a, b = plane_vectors(c1), plane_vectors(c2)
    if a is None or b is None or abs(abs(np.linalg.det(a)) / abs(np.linalg.det(b)) - 1) > 0.02:
        return False
    k = a @ np.linalg.inv(b); return bool(np.all(np.abs((k - np.round(k)) @ b) < tol))


def channels(d, plane, nk=10, nz=32):
    """Number of channels per area, M_k(w) = N_k(w) / (2 pi A), and their mean normal group
    velocity on an nk x nk grid of in-plane wavevectors of the lattice `plane`. N_k(w) is
    counted exactly: half the number of times the bands w(k_par, q_z) cross w over one
    period of q_z. The nk-average is scaled to the crystal's full-mesh M(w)."""
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    p = d["cell"]; u = PhonopyAtoms(numbers=d["Z"], cell=p, scaled_positions=d["pos"])
    ph = Phonopy(u, supercell_matrix=np.diag(d["sc"]), primitive_matrix=np.eye(3), symprec=1e-3)
    ph.force_constants = d["fc"].astype(float)
    B = np.linalg.inv(plane).T; area = abs(np.linalg.det(plane)); h = abs(np.linalg.det(p)) / area
    f = (np.arange(nk) + 0.5) / nk; k = np.array([[x, y] for x in f for y in f]) @ B
    qz = np.arange(nz) / nz / h
    q = np.array([[a, b, c] for a, b in k for c in qz]) @ p.T            # reduced coordinates
    ph.run_qpoints(q); w = 2 * np.pi * np.clip(ph.get_qpoints_dict()["frequencies"], 0, None) * 1e12
    w = np.sort(w.reshape(nk * nk, nz, -1), axis=2); w2 = np.roll(w, -1, axis=1)
    lo, hi = np.minimum(w, w2), np.maximum(w, w2); v = (hi - lo) / (2 * np.pi / (nz * h) * 1e10)
    N = np.zeros((nk * nk, NW)); F = np.zeros_like(N)
    for i in range(nk * nk):
        a = np.searchsorted(W, lo[i].ravel()); b = np.searchsorted(W, hi[i].ravel())
        for acc, wt in ((N, np.ones(a.size)), (F, v[i].ravel())):
            c = np.bincount(a, wt, NW + 1) - np.bincount(b, wt, NW + 1); acc[i] = np.cumsum(c)[:NW]
    V = np.divide(F, N, out=np.zeros_like(F), where=N > 0.5)
    M = 0.5 * N / (2 * np.pi * area * 1e-20); m = M.mean(0)
    M *= np.clip(np.divide(d["M"], m, out=np.ones_like(m), where=m > 0), 0.5, 2.0)
    return M, V


def _tz(d1, V1, d2, V2):
    z1, z2 = float(d1["rho"]) * V1, float(d2["rho"]) * V2
    return np.divide(4 * z1 * z2, (z1 + z2) ** 2, out=np.zeros_like(z1), where=(z1 + z2) > 0)


def specular_flux(d1, d2, mid=None):
    """Spectral flux that crosses a coherent interface with k_par conserved: at each k_par
    the smaller number of channels, times the impedance factor 4 Z1 Z2/(Z1+Z2)^2, Z = rho v.
    Equals M for two identical crystals. `mid`: a superlattice between them, whose own
    Bloch phonons then carry the heat."""
    pl = plane_vectors(d1["cell"]); M1, V1 = channels(d1, pl); M2, V2 = channels(d2, pl)
    if mid is None:
        return (_tz(d1, V1, d2, V2) * np.minimum(M1, M2)).mean(0)
    M3, V3 = channels(mid, pl)
    return (_tz(d1, V1, mid, V3) * _tz(mid, V3, d2, V2) * np.minimum(np.minimum(M1, M2), M3)).mean(0)


def coherent_flux(d1, d2):
    """Diffuse mismatch at a coherent interface of two crystals: the lattice of the interface
    conserves k_par (up to its own reciprocal vectors), so the channels are shared out at each
    k_par separately, <M1 M2/(M1+M2)>_k. Never above the ordinary diffuse limit."""
    pl = plane_vectors(d1["cell"]); M1, _ = channels(d1, pl); M2, _ = channels(d2, pl); s = M1 + M2
    return np.divide(M1 * M2, s, out=np.zeros_like(s), where=s > 0).mean(0)


# ------------------------------------------------------------------ surface vibrations
def surface_ratio(d, depth=15.0, nk=14, rc=6.5, sigma=0.35):
    """Local density of states of the outermost atoms of the crystal cut normal to c,
    relative to the bulk (per degree of freedom, on the grid W). A slab is built from the
    crystal's own force constants, bonds across the cuts removed and the self terms
    restored by translational invariance; mean of its two surfaces, cut where the coupling
    is weakest. Smoothed with sigma (THz)."""
    cell, pos, sc = np.asarray(d["cell"], float), np.asarray(d["pos"], float), np.asarray(d["sc"], int)
    fc = np.asarray(d["fc"], float); n = len(pos); cart = pos @ cell
    from ase.data import atomic_masses
    mass = atomic_masses[np.asarray(d["Z"])]
    from phonopy import Phonopy
    from phonopy.structure.atoms import PhonopyAtoms
    ph = Phonopy(PhonopyAtoms(numbers=d["Z"], cell=cell, scaled_positions=pos), supercell_matrix=np.diag(sc), primitive_matrix=np.eye(3), symprec=1e-3)
    S = ph.supercell; sp_, sC = S.positions, S.cell; inv = np.linalg.inv(sC); p2s = list(ph.primitive.p2s_map); s2u = np.asarray(S.s2u_map); u2p = {a: k for k, a in enumerate(p2s)}
    ic = np.linalg.inv(cell); rows = []                       # (i, j, lattice vector, Phi)
    sh = np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T @ sC
    for i, a in enumerate(p2s):
        F = fc[i] if fc.shape[0] == n else fc[a]
        dv = sp_ - sp_[a]; f = dv @ inv; dv = (f - np.round(f)) @ sC
        for b in range(len(sp_)):
            v = dv[b] + sh; r = np.linalg.norm(v, axis=1); r0 = r.min()
            if r0 > rc or r0 < 0.1:
                continue
            j = u2p[s2u[b]]; im = v[r < r0 + 1e-3]
            for w in im:
                R = np.round((w - cart[j] + cart[i]) @ ic).astype(int); rows.append((i, j, *R, *(F[b] / len(im)).ravel()))
    rows = np.array(rows); pl = plane_vectors(cell)
    # atoms of the slab: lattice points folded into the in-plane cell, z in (0, depth]
    r = np.arange(-14, 15); I = np.array(np.meshgrid(r, r, r)).reshape(3, -1).T; T = I @ cell; ip = np.linalg.inv(pl)
    A = []
    for i in range(n):
        x = T + cart[i]; g = x[:, :2] @ ip; q = np.all((g > -1e-4) & (g < 1 - 1e-4), axis=1) & (x[:, 2] > -1e-3) & (x[:, 2] <= depth + 8)
        for t, y in zip(I[q], x[q]):
            A.append((y[2], i, *t))
    A = np.array(sorted(A)); z = A[:, 0]
    # weakest cuts near both ends: largest gaps within one period
    def cut(lo, hi):
        zz = np.unique(np.round(z[(z >= lo) & (z <= hi)], 2)); g = np.diff(zz); k = int(np.argmax(g)); return zz[k] + g[k] / 2
    h = abs(np.linalg.det(cell)) / abs(np.linalg.det(pl)); w = max(h * 1.05, 2.8)
    c0, c1 = cut(0, min(w + 1, 7)), cut(depth, depth + 7.5); A = A[(z > c0) & (z < c1)]; z = A[:, 0]; N = len(A)
    if N < 3 or N > 160:
        return None
    key = {}
    for a, (_, i, *t) in enumerate(A):
        x = np.array(t, float) @ cell + cart[int(i)]; key[a] = x
    X = np.array([key[a] for a in range(N)]); ty = A[:, 1].astype(int); m3 = np.repeat(mass[ty], 3)
    B = 2 * np.pi * np.linalg.inv(pl).T; fr = (np.arange(nk) + 0.5) / nk; ks = np.array([[u, v] for u in fr for v in fr[: nk // 2]]) @ B
    pairs = []; self_ = np.zeros((N, 3, 3))
    by = [rows[rows[:, 0] == i] for i in range(n)]
    for a in range(N):
        rr = by[ty[a]]; tgt = X[a] - cart[ty[a]] + (rr[:, 2:5] @ cell) + cart[rr[:, 1].astype(int)]
        for y, j, P in zip(tgt, rr[:, 1].astype(int), rr[:, 5:].reshape(-1, 3, 3)):
            c = np.nonzero((ty == j) & (np.abs(z - (y[2])) < 0.05))[0]
            for b in c:
                L = (y[:2] - X[b, :2]) @ ip
                if np.all(np.abs(L - np.round(L)) < 0.03):
                    pairs.append((a, b, *(np.round(L) @ pl), P)); self_[a] -= P; break
    top = np.zeros(N, bool); zt, zb = z.max(), z.min(); top[(z > zt - 0.6) | (z < zb + 0.6)] = True
    edges = np.concatenate([[W[0] - DW / 2], W + DW / 2]); g = np.zeros(NW)
    pa = np.array([p[0] for p in pairs]); pb = np.array([p[1] for p in pairs]); pR = np.array([p[2:4] for p in pairs], float); pP = np.array([p[4] for p in pairs])
    for k in ks:
        D = np.zeros((N, N, 3, 3), complex); np.add.at(D, (pa, pb), pP * np.exp(1j * pR @ k)[:, None, None])
        D[np.arange(N), np.arange(N)] += self_; D = D.transpose(0, 2, 1, 3).reshape(3 * N, 3 * N); D = D / np.sqrt(np.outer(m3, m3)); D = 0.5 * (D + D.conj().T)
        e, v = np.linalg.eigh(D); om = np.sqrt(np.clip(e, 0, None) * 1.602176634e-19 / 1e-20 / AMU)
        wt = (np.abs(v.reshape(N, 3, -1)) ** 2).sum(1)[top].sum(0) / (3 * top.sum()); g += np.histogram(om, edges, weights=wt)[0]
    g /= len(ks) * DW
    s = sigma * 2 * np.pi * 1e12 / DW; kx = np.arange(-int(4 * s), int(4 * s) + 1); ker = np.exp(-0.5 * (kx / s) ** 2); ker /= ker.sum()
    sm = lambda y: np.convolve(y, ker, "same"); b = np.asarray(d["D"], float) / (3 * float(d["n"]))
    gs, bs = sm(g), sm(b); ratio = np.divide(gs, bs, out=np.zeros(NW), where=bs > 1e-3 * bs.max())
    # long wavelengths (below the slab's and grid's resolution): the exact free-surface factor 2
    lo = W < 2 * np.pi * 1.5e12; ratio = np.where(lo, 2.0, ratio)
    return np.clip(ratio, 0.0, 6.0)
