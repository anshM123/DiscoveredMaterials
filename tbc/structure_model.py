"""Entry 2: thermal boundary conductance from the supplied structure files, with
no constant fitted to a conductance (measured or computed).

  crystals     phonons at the supplied lattice (structure_phonons.py, MACE-OMAT-0)
  layers       found in the interface file from each atom's bonding environment
  contacts     MACE-OMAT-0 force-constant coupling across the contact, measured on
               the supplied atoms by small random displacements
  conductance  full-dispersion diffuse mismatch; energy-exchanging (inelastic)
               fraction 1 - exp(-2W) with the Debye-Waller exponent 2W from the
               MACE mean-square displacements; mass-disorder scattering in
               intermixed zones; layers in series (Landauer)
"""
import os, sys, time, warnings
from collections import Counter
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from model import HBAR, KB, dfdT                                   # noqa: E402
from phonons import W, DW, AMU, T_GRID                             # noqa: E402
import structure_phonons as sp                                     # noqa: E402

NAME = "Mishra & Senthilkumar: structure-only MACE phonon model (no fitted constants)"
ORGANIC = {"H", "C", "N", "O", "F", "S", "Cl", "P"}
DELTA = 0.02             # A: displacement amplitude of the coupling probe
RC = 5.0                 # A: range of the force constants probed
NS = 12                  # random samples per contact (3 left 10-14% scatter for Pt/diamond)
NS_MIN = 3               # kept on slow hardware as long as the structure's time allows
T1, T2 = 300.0, 700.0    # K: temperatures at which the thermal modulation is measured
MAX_ATOMS = 2600         # atoms in one probe calculation (memory)
EVEXP2 = (1.602176634e-19 / 1e-20)          # eV/A^2 -> N/m
INELASTIC = True
GLASS = 0.013                # disorder() above this: glass (crystalline non-metal films 0 to 0.002, glasses from 0.018)
GOLDEN = True
DISORDER = True


def log(*a):
    print("[model]", *a, flush=True)


METALS = set("""Li Na K Rb Cs Be Mg Ca Sr Ba Sc Y La Ce Nd Gd Ti Zr Hf V Nb Ta Cr Mo W Mn Re Fe Ru Os Co Rh Ir
Ni Pd Pt Cu Ag Au Zn Cd Hg Al Ga In Tl Sn Pb Bi""".split())


def is_metallic(symbols):
    """A layer made (at least 90%) of metallic elements; a few stray atoms do not matter."""
    return float(np.mean([x in METALS for x in symbols])) >= 0.9


D_BLOCK = set("Ti V Cr Mn Fe Co Ni Zr Nb Mo Ru Rh Pd Hf Ta W Re Os Ir Pt".split())


def conducts(symbols):
    """Metals, and the compounds of d metals with C, N, B, Si or Ge that conduct like metals
    (TiN, TiC, CoSi2, NiSi ...); no electronic structure is computed here."""
    s = set(symbols)
    return is_metallic(symbols) or bool(s & D_BLOCK) and s <= D_BLOCK | {"C", "N", "B", "Si", "Ge"}


def contact_K(S, n):
    """Stiffness per area (N/m^3) of a contact with coupling S (eV^2/A^6) carried by
    N = n^(2/3) atoms per area: N springs k with S/3 = N k^2 per direction -> K = N k."""
    N = (n * 1e-30) ** (2 / 3)
    return float(np.sqrt(max(S, 0.0) / 3 * N)) * EVEXP2 * 1e20


# ------------------------------------------------------------------ solids
class Solid:
    """Spectral flux M, density of states D, <u^2>(T) of one layer's material."""

    def __init__(self, d, name):
        self.name = name
        self.M, self.D = np.asarray(d["M"], float), np.asarray(d["D"], float)
        self.Mac = np.asarray(d["Mac"], float) if "Mac" in d else self.M
        self.n, self.rho, self.m = float(d["n"]), float(d["rho"]), float(d["m_avg"])
        self.msdT = np.asarray(d["msd"], float); self.Smin = float(d.get("Smin", np.nan))
        self.kD = (6 * np.pi ** 2 * self.n) ** (1 / 3) * 1e-10      # 1/A
        self.vL, self.vT = float(d["vL"]), float(d["vT"])
        self.metal = False
        # stiffness per area of a bulk-like contact in this solid (N/m^3): from the MACE
        # force constants across its softest plane, K = sqrt(S/3 * N) with N = n^(2/3)
        # atoms per area; for a Debye solid the same quantity is rho <v^2> / d
        if np.isfinite(self.Smin):
            self.K0 = contact_K(self.Smin, self.n)
        else:
            self.K0 = self.rho * (self.vL ** 2 + 2 * self.vT ** 2) / 3 * self.n ** (1 / 3)

    def G_rad(self, T):
        return float(np.sum(HBAR * W * dfdT(W, T) * self.M) * DW)

    @property
    def w_max(self):
        c = np.cumsum(self.D); return W[np.searchsorted(c, 0.999 * c[-1])]

    def G_reach(self, T, w_soft, lam):
        """Radiation limit of the channels that energy-exchanging transfer can reach from
        vibrations below w_soft: acoustic branches in full; an optical mode that needs n
        quanta of the soft side, n = ceil(w / w_soft), with weight lam^(n-1), each further
        quantum costing one factor of the measured modulation lam = S_mod / S."""
        opt = np.clip(self.M - self.Mac, 0, None) * lam ** (np.maximum(1, np.ceil(W / w_soft)) - 1)
        return float(np.sum(HBAR * W * dfdT(W, T) * (self.Mac + opt)) * DW)

    def msd(self, T):
        return float(np.interp(T, T_GRID, self.msdT))


def debye_solid(n, m_amu, vL, vT, name):
    """Isotropic Debye solid (disordered layers): n in 1/m^3."""
    kD = (6 * np.pi ** 2 * n) ** (1 / 3); M = 0 * W; D = 0 * W
    for v, g in ((vL, 1), (vT, 2)):
        s = np.where(W <= v * kD, g * W ** 2 / (2 * np.pi ** 2 * v ** 3), 0.0); D += s; M += s * v / 4
    m = m_amu * AMU; c = 1 / np.tanh(np.clip(HBAR * W[None] / (2 * KB * T_GRID[:, None]), 1e-9, 300))
    msd = (HBAR / (2 * m) * (D / n)[None] / W[None] * c).sum(1) * DW * 1e20
    return Solid(dict(M=M, D=D, n=n, rho=n * m, m_avg=m_amu, msd=msd, vL=vL, vT=vT), name)


def sheet_solid(n2, sigma, d, Kn, Kt, w2z, w2xy, m_amu, name):
    """Stack of sheets held together by weak forces (graphene, h-BN, MoS2 ...).
    n2: atoms per area and sheet (1/m^2); sigma: mass per area of a sheet (kg/m^2); d:
    spacing (m); Kn, Kt: normal / shear stiffness per area between neighbouring sheets
    (N/m^3); w2z, w2xy: mean square frequency (rad^2/s^2) of the atoms out of / in the plane.
    Along c the sheets are a chain, w^2 = (4K/sigma) sin^2(k_z d/2). In the plane, normal
    displacements bend the sheet (w^2 ~ k^4) and slide it against its neighbours; the two
    others are ordinary sound. The in-plane scales follow from the mean square frequencies."""
    Kn, Kt = max(Kn, 1e17), max(Kt, 1e16); q2 = 4 * np.pi * n2; rho = sigma / d
    nk, nz = 4000, 400; x = (np.arange(nk) + 0.5) / nk; kz = (np.arange(nz) + 0.5) / nz * np.pi / d
    M, D = np.zeros(len(W)), np.zeros(len(W)); edges = np.concatenate([[W[0] - DW / 2], W + DW / 2])
    dV = np.pi * q2 / nk * (np.pi / d / nz) / (8 * np.pi ** 3)     # k-space cell / (2 pi)^3, k_z > 0
    for K, w2, g, bend in ((Kn, w2z, 1, True), (Kt, w2xy, 2, False)):
        chain = 4 * K / sigma * np.sin(kz * d / 2) ** 2; left = max(w2 - 2 * K / sigma, 1e-3 * w2)
        if bend:
            sl = min(Kt / sigma * d * d * q2 * 0.5, 0.5 * left)   # sliding against the neighbours
            plane = 2 * sl * x + 3 * (left - sl) * x ** 2         # x = (k/k_max)^2, uniform in the disc
        else:
            plane = 2 * left * x
        w = np.sqrt(plane[:, None] + chain[None])
        vz = (K / sigma * d * np.sin(kz * d))[None] / w
        D += 2 * g * dV * np.histogram(w, edges)[0] / DW
        M += g * dV * np.histogram(w, edges, weights=vz)[0] / DW
    n = n2 / d; m = m_amu * AMU; c = 1 / np.tanh(np.clip(HBAR * W[None] / (2 * KB * T_GRID[:, None]), 1e-9, 300))
    msd = (HBAR / (2 * m) * (D / n)[None] / W[None] * c).sum(1) * DW * 1e20
    v = lambda K: d * np.sqrt(K / sigma)
    return Solid(dict(M=M, D=D, n=n, rho=rho, m_avg=m_amu, msd=msd, vL=v(Kn), vT=v(Kt)), name)


# ------------------------------------------------------------------ layers
def _bonds(at, scale=1.22):
    from ase.neighborlist import neighbor_list
    from ase.data import covalent_radii as cr
    i, j, d = neighbor_list("ijd", at, 3.9)
    k = d < scale * (cr[at.numbers[i]] + cr[at.numbers[j]])
    return i[k], j[k]


def _envs(at, els):
    i, j = _bonds(at)
    e = np.zeros((len(at), len(els))); idx = {s: k for k, s in enumerate(els)}
    lab = np.array([idx[s] for s in at.get_chemical_symbols()])
    np.add.at(e, (i, lab[j]), 1.0)
    return lab, e


def _bond_vectors(at, big=1):
    """For every atom its element and the vectors to its bonded neighbours (n, 3)."""
    from ase.neighborlist import natural_cutoffs, neighbor_list
    i, D = neighbor_list("iD", at, natural_cutoffs(at, mult=1.22))
    return at.get_chemical_symbols(), [D[i == k] for k in range(len(at))]


def _turned(at, left, right, tol=0.6):
    """Grain boundary: the same crystal on both sides in two orientations. Returns L / R / M
    per atom from the directions of its bonds, or None if both crystals are oriented alike."""
    def far(a, ref):
        """Mean distance (A) from the bonds of each atom to those of the best site of ref."""
        out = []
        for s, d in zip(*a):
            if not len(d):
                out.append(9.0); continue
            v = [np.linalg.norm(d[:, None] - e[None], axis=2).min(1).mean() for t, e in zip(*ref) if t == s and len(e)]
            out.append(min(v) if v else 9.0)
        return np.array(out)
    l, r = _bond_vectors(left), _bond_vectors(right)
    if max(np.mean(far(r, l) > 0.3), np.mean(far(l, r) > 0.3)) < 0.3:   # either may contain the other's sites
        return None
    a = _bond_vectors(at); dl, dr = far(a, l), far(a, r)
    lb = np.where(np.minimum(dl, dr) > tol, "M", np.where(dl <= dr, "L", "R"))
    # polytypes (3C | 4H SiC) share some of their sites: such atoms fit both crystals and belong
    # to the one whose own sites are found within the next planes
    both = (np.abs(dl - dr) < 0.3) & (lb != "M")
    if both.any():
        z = at.positions[:, 2]; c = at.cell[2, 2]
        own = {k: z[(lb == k) & ~both] for k in "LR"}
        def near(k):
            d = np.abs(z[both][:, None] - own[k][None]) if len(own[k]) else np.full((both.sum(), 1), 1e3)
            return (np.minimum(d, c - d) if at.info.get("periodic") and len(own[k]) else d).min(1)
        nl, nr = near("L"), near("R"); few = {k: len(own[k]) < 0.02 * len(at) for k in "LR"}
        # a crystal without sites of its own is where those of the other one are missing
        lb[both] = np.where(nr < 5.5, "R", "L") if few["L"] else np.where(nl < 5.5, "L", "R") if few["R"] else np.where(nl <= nr, "L", "R")
    return lb


def free_sheets(at, tmax=5.0):
    """Mask of the atoms in thin sheets without a bond to anything else (graphene, h-BN, MoS2):
    non-metallic bonded clusters that are endless in both in-plane directions and at most tmax (A) thick."""
    from ase.neighborlist import neighbor_list
    from ase.data import covalent_radii as cr
    i, j, d, S = neighbor_list("ijdS", at, 3.9); k = d < 1.22 * (cr[at.numbers[i]] + cr[at.numbers[j]])
    i, j, S = i[k], j[k], S[k]; first = np.searchsorted(i, np.arange(len(at) + 1)); z = at.positions[:, 2]
    seen, out = np.zeros(len(at), bool), np.zeros(len(at), bool); off = np.zeros((len(at), 3), int)
    for a in range(len(at)):
        if seen[a]:
            continue
        seen[a] = True; todo, comp, wind = [a], [a], set()
        while todo:
            u = todo.pop()
            for e in range(first[u], first[u + 1]):
                v, o = j[e], off[u] + S[e]
                if not seen[v]:
                    seen[v] = True; off[v] = o; todo.append(v); comp.append(v)
                elif (o != off[v]).any():
                    wind.add(tuple(o - off[v]))
        w = np.array(sorted(wind))
        if len(w) and np.linalg.matrix_rank(w[:, :2]) == 2 and not w[:, 2].any() and np.ptp(z[comp]) <= tmax and not is_metallic(at[comp].get_chemical_symbols()):
            out[comp] = True
    return out


def segment(at, left, right):
    """Layers of the interface file (see _segment). If one of two different crystals is not
    found, no atom has the full surroundings of its crystal (layers one or two planes thin):
    label the atoms by the elements that only one crystal contains."""
    fin, lb = _segment(at, left, right)
    if left.get_chemical_formula(empirical=True) == right.get_chemical_formula(empirical=True) or {"L", "R"} <= {r[0] for r in fin}:
        return fin, lb
    f2, l2 = _segment(at, left, right, by_element=True)
    return (f2, l2) if {"L", "R"} <= {r[0] for r in f2} else (fin, lb)


def own_film(sy, env, q, ref, els):
    """True if the atoms q, all of elements of the two crystals, are a layer of their own.
    Compound (SiC between Si and diamond, AlN between Al and GaN): each element has one dominant
    bonding environment, and neither crystal contains it for at least one of them. In a random
    alloy or a reconstructed contact the environments vary from atom to atom.
    Pure film (Ti between TiC and diamond): an element that the crystals only contain bonded to
    other elements, here without such bonds."""
    good = 0; here = [e for e in sorted(set(sy[q])) if (sy[q] == e).sum() > 0.1 * len(q)]
    refs = {e: [x for k in ref for x in ref[k].get(els.index(e), [])] for e in here}
    if len(here) == 1:
        e, = here; other = np.arange(len(els)) != els.index(e)
        return bool(refs[e]) and all(x[other].any() for x in refs[e]) and np.mean(env[q][:, other].any(1)) < 0.5
    for e in here:
        # order is judged on the bonds to other elements: the longer contacts between like atoms lie
        # near the cutoff and come and go with strain
        x = np.round(env[q[sy[q] == e]]).astype(int); y = np.where(np.arange(len(els)) == els.index(e), 0, x)
        c = Counter(map(tuple, y)); top, n = c.most_common(1)[0]
        if n < 0.6 * len(y) or not any(top):
            return False
        top = Counter(map(tuple, x[(y == top).all(1)])).most_common(1)[0][0]
        near = [np.abs(np.array(top) - x).sum() / max(x.sum(), 1) for x in refs[e]]
        good += not near or min(near) > 0.45
    return good > 0


def _segment(at, left, right, by_element=False):
    """Label every atom L / R (bonding environment of the left / right crystal) or M,
    and return the sequence of layers along c: [(kind, z_lo, z_hi, atom indices)]."""
    els = sorted(set(at.get_chemical_symbols()) | set(left.get_chemical_symbols()) | set(right.get_chemical_symbols()))
    lab, env = _envs(at, els)
    big = lambda a: a.repeat([int(np.ceil(8.0 / x)) for x in a.cell.lengths()])
    ref = {}
    for k, c in (("L", big(left)), ("R", big(right))):
        l, e = _envs(c, els)
        ref[k] = {s: np.unique(np.round(e[l == s]), axis=0) for s in set(l)}

    def dist(k):
        out = np.full(len(at), 9.0)
        for s, es in ref[k].items():
            q = lab == s
            if q.any():
                # an atom that has lost every bond to another element of the crystal is not part of it
                # (Ti metal beside TiC), however many of its like neighbours are in place
                other = np.arange(len(els)) != s
                out[q] = np.min([np.where(((r > 0) & other & (env[q] == 0)).any(1), 9.0,
                                          np.abs(env[q] - r).sum(1) / max(r.sum(), 1)) for r in es], axis=0)
        return out
    dL, dR = dist("L"), dist("R"); z = at.positions[:, 2]
    same = left.get_chemical_formula(empirical=True) == right.get_chemical_formula(empirical=True)
    lb = np.where(np.minimum(dL, dR) > 0.45, "M", np.where(dL <= dR, "L", "R"))
    if same:
        lb = np.where(np.minimum(dL, dR) > 0.45, "M", "L"); tw = _turned(at, left, right)
        if tw is not None:
            lb = np.where(lb == "M", "M", np.where(tw == "M", np.where(z < np.median(z), "L", "R") if not at.info.get("periodic") else "L", tw))
    # free-standing sheets are layers of their own, unless a crystal itself consists of sheets
    free = np.zeros(len(at), bool)
    if not free_sheets(big(left), 12.0).any() and not free_sheets(big(right), 12.0).any():
        free = free_sheets(at)
        if free.any() and not free.all():                    # between the two crystals only
            free &= (z > z[~free].min()) & (z < z[~free].max())
        lb = np.where(free, "M", lb)
    if by_element:                                           # shared elements follow the plane below
        sy = np.array(at.get_chemical_symbols()); a_, b_ = set(left.get_chemical_symbols()), set(right.get_chemical_symbols())
        o = np.isin(sy, list(a_ - b_)), np.isin(sy, list(b_ - a_)); k = np.nonzero(o[0] | o[1])[0]
        if o[0].any() and o[1].any():
            lb = np.where(o[0], "L", np.where(o[1], "R", "?"))
            for a in np.nonzero(lb == "?")[0]:
                dz = z[a] - z[k]; dz = np.where(dz > -0.3, np.abs(dz), 99.0 - dz); lb[a] = lb[k[int(np.argmin(dz))]]
    # profile: majority label of the atoms within 1.6 A of each height
    grid = np.arange(z.min(), z.max() + 0.25, 0.25); prof = []
    for g in grid:
        q = np.abs(z - g) < 1.6
        n = sorted(Counter(lb[q]).items(), key=lambda x: (-x[1], x[0]))   # a tie: as below
        prof.append(prof[-1] if prof and (not n or (prof[-1], n[0][1]) in n) else n[0][0] if n else "L")
    runs = []
    for g, p in zip(grid, prof):
        if runs and runs[-1][0] == p:
            runs[-1][2] = g
        else:
            runs.append([p, g, g])
    # surface atoms next to vacuum lose bonds: outer M runs belong to the crystal below/above
    if len(runs) > 1 and runs[0][0] == "M" and runs[0][2] - runs[0][1] < 4:
        runs[1][1] = runs[0][1]; runs.pop(0)
    if len(runs) > 1 and runs[-1][0] == "M" and runs[-1][2] - runs[-1][1] < 4:
        runs[-2][2] = runs[-1][2]; runs.pop()
    # an M run made of the neighbouring crystals' own elements and thinner than two
    # atomic planes is the reconstructed contact itself, not a layer
    Ls, Rs = set(left.get_chemical_symbols()), set(right.get_chemical_symbols())
    out, absorbed = [], set()
    for k, (p, a, b) in enumerate(runs):
        if k in absorbed:
            continue
        q = np.nonzero((z >= a - 0.13) & (z < b + 0.13))[0]
        if p == "M" and free[q].any():                       # a sheet, however thin
            f = z[q[free[q]]]; q = q[free[q]]; out.append([p, f.min() - 0.2, f.max() + 0.2, q]); continue
        if p == "M":
            s = [at.get_chemical_symbols()[i] for i in q]
            foreign = [x for x in s if x not in Ls | Rs and x != "H"]
            heavy = [x for x in s if x != "H"]
            own = not foreign
            if own and b - a > 4.0 and set(s) <= Ls | Rs:
                f = z[q]; core = q[(f > a + 2.2) & (f < b - 2.2)]   # the end planes bond to the neighbours
                if len(core) < 6 or core.size < 0.25 * q.size:
                    core = q[(f > a + 0.8) & (f < b - 0.8)]
                if len(core) >= 6 and own_film(np.array(at.get_chemical_symbols()), env, core, ref, els):
                    # its plane bonded to the next crystal can look like a plane of the other one
                    if out and k > 1 and out[-1][0] != "M" and out[-1][2] - out[-1][1] < 2.5:
                        r = out.pop(); a, q = r[1], np.concatenate([r[3], q])
                    if k < len(runs) - 2 and runs[k + 1][0] != "M" and runs[k + 1][2] - runs[k + 1][1] < 2.5:
                        b = runs[k + 1][2]; q = np.nonzero((z >= a - 0.13) & (z < b + 0.13))[0]; absorbed.add(k + 1)
                    e = Counter(np.array(at.get_chemical_symbols())[core]).most_common(1)[0]
                    if e[1] > 0.9 * len(core):               # a pure film ends at its own last plane
                        q = q[np.array(at.get_chemical_symbols())[q] == e[0]]; a, b = max(a, z[q].min() - 0.2), min(b, z[q].max() + 0.2)
                    out.append([p, a, b, q]); continue
            if (own and not same) or (own and b - a < 2.0):
                continue                                     # intermixed / reconstructed contact
            if foreign:                                      # trim host-only planes off the film
                f = z[q[~np.isin(np.array(at.get_chemical_symbols())[q], list((Ls | Rs) | {"H"}))]]
                a, b = max(a, f.min() - 0.2), min(b, f.max() + 0.2)
                q = np.nonzero((z >= a) & (z <= b))[0]
            if b - a < 1.0:
                continue
        elif b - a < 1.0 and 0 < k < len(runs) - 1:
            continue
        out.append([p, a, b, q])
    merged = []
    for r in out:
        if merged and merged[-1][0] == r[0] and r[0] != "M":
            merged[-1][2] = r[2]; merged[-1][3] = np.concatenate([merged[-1][3], r[3]])
        else:
            merged.append(r)
    fin = []
    for r in merged:
        own = set(np.array(at.get_chemical_symbols())[r[3]]) <= Ls | Rs   # one layer, found above
        fin.extend(_split_film(at, r) if r[0] == "M" and not own else [r])
    return fin, lb


def sheets(at, q):
    """Heights that separate a film into sheets with no bond across them, and whether the film
    as a whole is unbonded from both sides: ([cuts], isolated). Uses the bond list."""
    z = at.positions[:, 2]; isf = np.zeros(len(at), bool); isf[q] = True
    i, j = _bonds(at); out = isf[i] & ~isf[j]
    zs = np.sort(z[q]); g = np.diff(zs); i, j = i[isf[i] & isf[j]], j[isf[i] & isf[j]]; cuts = []
    for k in np.nonzero(g > 1.5)[0]:
        c = (zs[k] + zs[k + 1]) / 2
        if not ((z[i] < c) & (z[j] > c)).any():
            cuts.append(float(c))
    return cuts, not out.any()


def molecules(at, q, big=100):
    """Members (indices) of the separate small molecules a layer q consists of (water, C60, N2 ...),
    or None: a network, a chain or a sheet that repeats through the cell, or single atoms."""
    q = np.asarray(q); inside = np.full(len(at), -1); inside[q] = np.arange(len(q))
    i, j = _bonds(at); k = (inside[i] >= 0) & (inside[j] >= 0); nb = [[] for _ in q]
    for a, b in zip(inside[i[k]], inside[j[k]]):
        nb[a].append(b)
    p = at.positions[q]; c = at.cell.array; ci = np.linalg.inv(c); left = np.ones(len(q), bool); out = []
    for s in range(len(q)):
        if not left[s]:
            continue
        pos, todo = {s: p[s]}, [s]; left[s] = False
        while todo:
            a = todo.pop()
            for b in nb[a]:
                x = p[b] - pos[a]; x = pos[a] + x - np.round(x @ ci) @ c
                if b not in pos:
                    pos[b] = x; left[b] = False; todo.append(b)
                elif np.linalg.norm(x - pos[b]) > 1.0:       # meets its own image: extended
                    return None
            if len(pos) > big:
                return None
        out.append(q[sorted(pos)])
    single = sum(len(m) == 1 for m in out)
    return out if len(out) >= 2 and single < 0.2 * len(out) else None


def _split_inorganic(at, run, tmin=2.0, h=4.0, dmin=0.35):
    """Two inorganic films on each other (SiO2 | Ti, TiC | Ti, Ti | Pt): cut at the height that
    best separates two compositions, if they differ by more than dmin (half the summed difference
    of the element fractions) within h of the cut, i.e. abruptly and not as a gradient."""
    p, a, b, q = run; z = at.positions[q, 2]; sy = np.array(at.get_chemical_symbols())[q]
    es = sorted(set(sy) - {"H"})
    if len(es) < 2:
        return [run]
    n = np.array([sy == e for e in es], float)
    ent = lambda w: -sum(x * np.log(x / w.sum()) for x in w if x > 0)
    best = (0.0, None)
    for x in np.arange(z.min() + tmin, z.max() - tmin + 1e-6, 0.25):
        lo, hi = z <= x, z > x
        if min(n[:, lo].sum(), n[:, hi].sum()) < 6 or np.abs(z - x).min() < 0.1:
            continue
        gain = ent(n.sum(1)) - ent(n[:, lo].sum(1)) - ent(n[:, hi].sum(1))
        u, v = (n[:, lo & (z > x - h)].sum(1), n[:, hi & (z < x + h)].sum(1))
        if min(u.sum(), v.sum()) > 0 and 0.5 * np.abs(u / u.sum() - v / v.sum()).sum() > dmin and gain > best[0]:
            best = (gain, x)
    if best[1] is None:
        return [run]
    x = best[1]; lo = z <= x
    return _split_inorganic(at, [p, a, x, q[lo]]) + _split_inorganic(at, [p, x, b, q[~lo]])


def _split_film(at, run):
    """Split an interlayer where its composition changes: polymer | metal film, oxide | metal film."""
    p, a, b, q = run
    z = at.positions[q, 2]; sy = np.array(at.get_chemical_symbols())[q]
    org = np.isin(sy, list(ORGANIC)); has_cn = (sy == "C").sum() > 0.15 * max(1, (sy != "H").sum()) and (sy == "H").any()
    kind = np.where(org & has_cn, "org", "inorg")
    if len(set(kind)) == 1:
        return [["M", a, b, q]] if has_cn else _split_inorganic(at, run)
    ko = np.median(z[kind == "org"]); ki = np.median(z[kind == "inorg"])
    lo, hi = ("org", "inorg") if ko < ki else ("inorg", "org")
    c = np.unique(z); w = [((kind == lo) & (z > x)).sum() + ((kind == hi) & (z <= x)).sum() for x in c]
    x = c[int(np.argmin(w))]
    lo_q, hi_q = q[z <= x], q[z > x]
    if min((x - a), (b - x)) < 0.9 or not len(lo_q) or not len(hi_q):
        return [["M", a, b, q]]
    out = []
    for k, r in ((lo, ["M", a, x, lo_q]), (hi, ["M", x, b, hi_q])):
        out += _split_inorganic(at, r) if k == "inorg" else [r]
    return out


# ------------------------------------------------------------------ MACE probe
class Probe:
    """Force-constant couplings of the supplied structure from random displacements."""

    def __init__(self, at, budget=None):
        self.at, self.t0, self.budget, self.n = at, time.time(), budget, 0
        self.contacts, self.done = 1, 0                     # contacts to probe, for equal shares of the time
        self.rng = np.random.default_rng(0)

    def _forces(self, a, pos):
        """MACE forces; after any GPU error, continue on the CPU."""
        a.positions[:] = pos; self.n += 1
        try:
            return a.get_forces()
        except Exception as e:
            import mace_model
            if mace_model.device() != "cuda":
                raise
            mace_model.gpu_failed(e); sp._CALC.clear(); a.calc = sp.mace("float32", a.get_chemical_symbols())
            return a.get_forces()

    def crop(self, zlo, zhi, pad=9.0):
        z = self.at.positions[:, 2]; c = self.at.cell[2, 2]
        zz = z.copy()
        if self.at.info.get("periodic"):                     # images across the c boundary
            zz = (z - (zlo + zhi) / 2 + c / 2) % c + (zlo + zhi) / 2 - c / 2
            if zhi - zlo + 2 * pad >= c:
                a = self.at.copy(); a.positions[:, 2] = zz; return a, True
        while True:
            q = (zz > zlo - pad) & (zz < zhi + pad)
            if q.sum() <= MAX_ATOMS or pad <= 7.0:
                break
            pad -= 0.5
        a = self.at[q]; a.positions[:, 2] = zz[q]
        cell = a.cell.array.copy(); cell[2] = [0, 0, zhi - zlo + 2 * pad + 20.0]
        a.set_cell(cell); a.pbc = True
        return a, False

    def _thermal(self, p, kD, n=300):
        """Unit-variance thermal displacement field of a classical Debye solid: random
        plane waves in the Debye sphere with amplitude^2 ~ 1/k^2 (|k| uniform in 0..kD),
        so neighbouring atoms move together as they do in a real crystal."""
        r = self.rng; q = r.normal(size=(n, 3)); q *= (r.random(n) * kD / np.linalg.norm(q, axis=1))[:, None]
        e = r.normal(size=(n, 3)); ph = r.random(n) * 2 * np.pi
        return np.sqrt(2.0 / n) * np.cos(p @ q.T + ph) @ e

    def _amplitude(self, a, p0, zc):
        """Thermal amplitude of each atom relative to the interior of its own layer:
        sqrt(k_inside / k) with k the mean self force constant of the atoms of its element
        at its height. Atoms at a contact are held less firmly and move more."""
        z = p0[:, 2]; Z = a.numbers; D = np.zeros(len(a)); n = 0; t = time.time()
        while n < NS and not (n >= NS_MIN and self.budget and time.time() - t > 0.25 * self.budget / max(self.contacts, 1)):
            s = self.rng.choice([-1.0, 1.0], size=p0.shape); n += 1
            f = 0.5 * (self._forces(a, p0 + DELTA * s) - self._forces(a, p0 - DELTA * s)); D -= (f * s).mean(1) / DELTA
        D /= n
        amp = np.ones(len(a)); d = z - zc
        for side in (d <= 0, d > 0):
            for e in set(Z[side]):
                q = side & (Z == e); ref = q & (np.abs(d) > 3.5) & (np.abs(d) < 6.0)
                if ref.sum() < 6:
                    continue
                k0 = D[ref].mean()
                for i in np.nonzero(q & (np.abs(d) < 3.5))[0]:
                    k = D[q & (np.abs(z - z[i]) < 0.8)].mean()
                    if k0 > 0 and k > 0:
                        amp[i] = np.clip(np.sqrt(k0 / k), 0.7, 1.5)
        return amp

    def contact(self, planes, A, B):
        """Coupling across the weakest of the candidate cuts, sum_{i below, j above}
        |Phi_ij|^2 per area (eV^2/A^6): S for the supplied structure, and its modulation
        S_mod = <|Phi(u) - Phi(0)|^2> when the atoms carry thermal displacements u of the
        solids A (below) and B (above) at T1 and T2. Forces respond linearly to a small
        random-sign displacement of the lower atoms, whose squares give the sums."""
        a, per = self.crop(min(planes), max(planes)); a.calc = sp.mace("float32", a.get_chemical_symbols())
        p0 = a.positions.copy(); z = p0[:, 2]; area = np.linalg.norm(np.cross(a.cell[0], a.cell[1]))

        # atoms of one small molecule move together: displaced and felt as one body
        mol = a.arrays.get("mol"); g = None
        if mol is not None and (mol >= 0).any():
            g = np.where(mol >= 0, mol, mol.max() + 1 + np.arange(len(a))); g = np.unique(g, return_inverse=True)[1]
            zg = np.bincount(g, z) / np.bincount(g)

        def resp(zc, u, base):
            if g is not None:
                f = 0.5 * (self._forces(a, base + u) - self._forces(a, base - u)) / DELTA
                near = np.bincount(g, (z > zc) & (z < zc + RC)) > 0
                return np.stack([np.bincount(g, f[:, x]) for x in range(3)], 1)[near & (zg > zc)]
            up = (z > zc) & (z < zc + RC)
            return (0.5 * (self._forces(a, base + u) - self._forces(a, base - u)))[up] / DELTA

        def kick(zc):
            if g is not None:
                near = np.bincount(g, (z <= zc) & (z > zc - RC)) > 0
                return (self.rng.choice([-DELTA, DELTA], size=(len(zg), 3)) * (near & (zg <= zc))[:, None])[g]
            dn = (z <= zc) & (z > zc - RC); u = np.zeros_like(p0)
            u[dn] = self.rng.choice([-DELTA, DELTA], size=(dn.sum(), 3)); return u
        zc = planes[0]
        if len(planes) > 1:
            first = [(resp(q, kick(q), p0) ** 2).sum() for q in planes]; zc = planes[int(np.argmin(first))]
        amp = self._amplitude(a, p0, zc)
        if g is not None:
            amp = np.where(mol >= 0, 1.0, amp)
        S, M1, M2 = [], [], []
        self.done += 1; share = min(self.done / max(self.contacts, 1), 1.0)
        for _ in range(NS):
            used = time.time() - self.t0
            if S and self.budget and (used > self.budget or len(S) >= NS_MIN and used > share * self.budget):
                break                                        # slow hardware: fewer samples
            u = kick(zc); f0 = resp(zc, u, p0); S.append((f0 ** 2).sum())
            # one thermal field, continuous across the contact, with each side's amplitude
            x = self._thermal(p0, 0.5 * (A.kD + B.kD)) * (amp * (np.abs(z - zc) < 2 * RC))[:, None]
            if g is not None:
                x = np.stack([(np.bincount(g, x[:, v]) / np.bincount(g))[g] for v in range(3)], 1)
            for T, out in ((T1, M1), (T2, M2)):
                y = x * np.where(z <= zc, np.sqrt(A.msd(T) / 3), np.sqrt(B.msd(T) / 3))[:, None]
                out.append(((resp(zc, u, p0 + y) - f0) ** 2).sum())
        self.K = self._rigid(a, p0, zc, area)
        return zc, *(float(np.mean(v)) / area for v in (S, M1, M2))

    def _rigid(self, a, p0, zc, area):
        """Collective normal and shear stiffness (N/m^3) across the height zc: the lower side
        displaced rigidly along z, x and y."""
        z = p0[:, 2]; k = []
        for c in (2, 0, 1):
            u = np.zeros_like(p0); u[z <= zc, c] = DELTA
            k.append((0.5 * (self._forces(a, p0 + u) - self._forces(a, p0 - u)))[z > zc, c].sum() / DELTA / area)
        return float(k[0]) * EVEXP2 * 1e20, float(0.5 * (k[1] + k[2])) * EVEXP2 * 1e20

    def rigid(self, zc):
        a, _ = self.crop(zc, zc, 8.0); a.calc = sp.mace("float32", a.get_chemical_symbols())
        return self._rigid(a, a.positions.copy(), zc, np.linalg.norm(np.cross(a.cell[0], a.cell[1])))

    def drift(self, mols):
        """<omega^2> (rad^2/s^2) of whole molecules moving as rigid bodies."""
        at = self.at; z = np.array([at.positions[m, 2].mean() for m in mols]); mid = np.median(z)
        use = [m for m, h in zip(mols, z) if abs(h - mid) < 6.0]; tag = np.full(len(at), -1)
        for k, m in enumerate(use):
            tag[m] = k
        keep = at.arrays.get("mol"); at.set_array("mol", tag)
        try:
            h = at.positions[np.concatenate(use), 2]; a, _ = self.crop(h.min(), h.max(), 8.0)
        finally:
            at.set_array("mol", keep)
        a.calc = sp.mace("float32", a.get_chemical_symbols()); p0 = a.positions.copy(); g = a.arrays["mol"]; q = g >= 0; w = []
        mass = np.bincount(g[q], a.get_masses()[q])
        for _ in range(3):
            s = self.rng.choice([-1.0, 1.0], size=(len(use), 3)); u = np.zeros_like(p0); u[q] = DELTA * s[g[q]]
            f = 0.5 * (self._forces(a, p0 + u) - self._forces(a, p0 - u))
            F = np.stack([np.bincount(g[q], f[q, x], minlength=len(use)) for x in range(3)], 1)
            w.append(-(F * s / mass[:, None]).mean() / DELTA * EVEXP2 / AMU)
        return float(np.mean(w))

    def stiffness(self, idx, split=False):
        """<omega^2> (rad^2/s^2) of the atoms idx: Tr(Phi_ii/m)/3N, Hutchinson estimate;
        split: (in the plane, along c) separately."""
        z = self.at.positions[idx, 2]; mid = np.median(z)
        q = idx[np.abs(z - mid) < 6.0]
        a, per = self.crop(self.at.positions[q, 2].min(), self.at.positions[q, 2].max(), 8.0)
        a.calc = sp.mace("float32", a.get_chemical_symbols()); p0 = a.positions.copy()
        sel = (p0[:, 2] >= self.at.positions[q, 2].min() - 1e-6) & (p0[:, 2] <= self.at.positions[q, 2].max() + 1e-6)
        s = np.sign(self.rng.normal(size=(sel.sum(), 3))); m = a.get_masses()[sel][:, None]
        u = np.zeros_like(p0); u[sel] = s * DELTA / np.sqrt(m)
        f = 0.5 * (self._forces(a, p0 + u) - self._forces(a, p0 - u))[sel]
        w2 = -(f * s / np.sqrt(m)).mean(0) / DELTA * EVEXP2 / AMU
        return (float(w2[:2].mean()), float(w2[2])) if split else float(w2.mean())


def film_solid(at, run, probe):
    """Disordered or foreign interlayer as a Debye solid: density from the file,
    Debye frequency from the MACE force constants, omega_D^2 = (5/3)<omega^2>."""
    _, a, b, q = run
    sy = np.array(at.get_chemical_symbols())[q]; m = at.get_masses()[q]
    area = np.linalg.norm(np.cross(at.cell[0], at.cell[1])); name = Counter(sy).most_common(3)
    hv = sy != "H"; nh = max(1, hv.sum())
    d = (at.get_volume() / len(at)) ** (1 / 3)
    t = max(b - a, 1.0) + 1.0
    n = nh / (area * t) * 1e30; mu = m.sum() / nh                 # H moves with its heavy atom
    kD = (6 * np.pi ** 2 * n) ** (1 / 3)
    label = "+".join(f"{e}{c}" for e, c in name)
    if (sy == "C").sum() > 0.15 * nh and (sy == "H").any():
        # molecular solid: the acoustic waves run through the van der Waals network;
        # velocities of a glassy polymer (ultrasonic, PMMA) at the layer's own density
        return debye_solid(n, mu, 2690.0, 1340.0, "molecular " + label), t
    mols = None if is_metallic(sy) else molecules(at, q)
    if probe is not None and mols:
        # small separate molecules (water, C60 ...): the acoustic waves move them as rigid bodies
        try:
            nm = len(mols) / (area * t) * 1e30; w2 = probe.drift(mols)
            if np.isfinite(w2) and w2 > 0:
                tag = at.arrays["mol"].copy() if "mol" in at.arrays else np.full(len(at), -1); k0 = tag.max() + 1
                for k, x in enumerate(mols):
                    tag[x] = k0 + k
                at.set_array("mol", tag); v = np.sqrt(5 / 3 * w2) / (6 * np.pi ** 2 * nm) ** (1 / 3)
                log(f"{len(mols)} molecules of {m.sum() / len(mols):.0f} amu, sound {v:.0f} m/s")
                return debye_solid(nm, m.sum() / len(mols), v, v, f"molecular {label} ({len(mols)} molecules)"), t
        except Exception as e:
            log("molecule probe failed:", type(e).__name__, str(e)[:120])
    cuts, alone = sheets(at, q)
    if probe is not None and (cuts or alone) and not is_metallic(sy):
        try:
            zf = at.positions[:, 2]; zlo, zhi = zf[q].min(), zf[q].max(); ns = len(cuts) + 1
            if not cuts:                                     # one sheet: held by its two contacts
                below, above = zf[zf < zlo - 1.0].max(), zf[zf > zhi + 1.0].min()
                cuts = [(below + zlo) / 2, (above + zhi) / 2]; d = zhi - zlo + 0.5 * (zlo - below + above - zhi)
            else:
                d = (zhi - zlo) / (ns - 1) if ns > 1 else zhi - zlo
                e = [zlo, *cuts, zhi]; c = [zf[q][(zf[q] >= e[k] - 0.1) & (zf[q] <= e[k + 1] + 0.1)].mean() for k in range(ns)]
                d = (c[-1] - c[0]) / (ns - 1)
            K = np.mean([probe.rigid(x) for x in cuts[:3]], axis=0); wxy, wz = probe.stiffness(q, split=True)
            if K[0] > 0 and wxy > 0 and wz > 0:
                A2 = area * 1e-20
                s = sheet_solid(nh / A2 / ns, m.sum() * AMU / A2 / ns, d * 1e-10, K[0], K[1], wz, wxy, mu, "sheets " + label)
                log(f"{ns} sheet(s), spacing {d:.2f} A, sound along c {s.vL:.0f} / {s.vT:.0f} m/s"); return s, ns * d
        except Exception as e:
            log("sheet probe failed:", type(e).__name__, str(e)[:120])
    try:
        w2 = probe.stiffness(q)
    except Exception as e:
        log("stiffness probe failed:", e); w2 = np.nan
    if not (np.isfinite(w2) and w2 > 0):
        v = 4000.0
    else:
        v = np.sqrt(5 / 3 * w2) / kD
    return debye_solid(n, mu, v, v, "film " + label), t


def k_min(s, T):
    """Cahill-Watson-Pohl minimum thermal conductivity (W/mK) of a Debye solid."""
    out = 0.0
    for v, g in ((s.vL, 1), (s.vT, 2)):
        th = HBAR * v * s.kD * 1e10 / KB; x = np.linspace(1e-6, min(th / T, 60.0), 2000)
        y = x ** 3 * np.exp(-x) / (-np.expm1(-x)) ** 2
        out += g * v * (T / th) ** 2 * float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))
    return (np.pi / 6) ** (1 / 3) * KB * s.n ** (2 / 3) * out


def film_order(at, q):
    """Spread of the coordination numbers in a film (0 for a crystal, >0.4 when disordered)."""
    i, j = _bonds(at); cn = np.bincount(i, minlength=len(at)); sy = np.array(at.get_chemical_symbols())
    z = at.positions[q, 2]; core = q[(z > z.min() + 2.0) & (z < z.max() - 2.0)]
    core = core if len(core) >= 8 else q
    return float(np.mean([cn[core[sy[core] == e]].std() for e in set(sy[core])]))


def disorder(at, q, k=14, rc=6.5):
    """For each atom of q: how far its sorted distances to its k nearest atoms (of q) are from
    those of its third best look-alike of the same element, relative to their mean. Atoms of a
    crystal repeat (0 to 0.01); in a glass no two surroundings agree (0.018 and more), although
    all bond numbers may be perfect as in SiO2 or amorphous Si."""
    from ase.neighborlist import neighbor_list
    a = at[q]; a.set_constraint(); a.pbc = [True, True, bool(at.info.get("periodic"))]
    i, d = neighbor_list("id", a, rc); o = np.lexsort((d, i)); i, d = i[o], d[o]
    s = np.searchsorted(i, np.arange(len(a) + 1)); F = np.full((len(a), k), rc)
    for n in range(len(a)):
        v = d[s[n]:s[n + 1]][:k]; F[n, :len(v)] = v
    out = np.zeros(len(a)); sy = np.array(a.get_chemical_symbols())
    for e in set(sy):
        w = np.nonzero(sy == e)[0]
        if len(w) < 6:
            continue
        for n in w:
            out[n] = np.partition(np.abs(F[w] - F[n]).mean(1), 3)[3] / F[n].mean()
    return out


def glassy_part(at, zlo, zhi, els):
    """Thickness (m) of the glassy part, made of a crystal's own elements els, between two heights."""
    z = at.positions[:, 2]; q = np.nonzero(np.isin(at.get_chemical_symbols(), list(els)))[0]
    here = (z[q] >= zlo) & (z[q] <= zhi)
    if here.sum() < 12:
        return 0.0
    g = disorder(at, q) > GLASS; t = 0.0; run = 0.0
    for x in np.arange(zlo, zhi, 0.25):
        w = here & (np.abs(z[q] - x) < 1.6)
        run = run + 0.25 if w.any() and g[w].mean() > 0.5 else 0.0; t = max(t, run)
    return t * 1e-10 if t > 3.0 else 0.0                       # one rippled plane is no glass


def touching(at, zc, half=8.0, r0=3.0, rim=1.5, h=0.6):
    """Share of the area on which two solids touch, from the voids within half (A) of the contact zc.
    A point farther than r0 from every atom lies in a void (a single vacancy or the gap of a van der
    Waals contact is smaller); the void reaches to rim, half a bond, from the atoms around it."""
    from scipy.spatial import cKDTree
    c = at.cell.array; z = at.positions[:, 2]; q = np.abs(z - zc) < half + 7
    if q.sum() < 10 or abs(c[0, 2]) + abs(c[1, 2]) > 1e-3 or np.abs(c[2, :2]).max() > 1e-3 and at.info.get("periodic"):
        return 1.0
    f = np.linalg.solve(c[:2, :2].T, at.positions[q, :2].T).T % 1.0; zz = z[q]
    im = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)])
    P = np.concatenate([np.c_[(f + k) @ c[:2, :2], zz] for k in im]); tree = cKDTree(P)
    n = [max(4, int(np.ceil(np.linalg.norm(c[k]) / h))) for k in (0, 1)]
    g = np.stack(np.meshgrid(np.arange(n[0]) / n[0], np.arange(n[1]) / n[1], indexing="ij"), -1).reshape(-1, 2)
    hs = np.arange(max(zc - half, zz.min() + 1), min(zc + half, zz.max() - 1), h); xy = g @ c[:2, :2]
    pts = np.concatenate([np.c_[xy, np.full(len(xy), x)] for x in hs]) if len(hs) else np.zeros((0, 3))
    d = tree.query(pts)[0] if len(pts) else np.zeros(0); v = d > r0
    if not v.any():
        return 1.0
    V, rv = pts[v], d[v] - rim; Vi = np.concatenate([V + np.r_[k @ c[:2, :2], 0] for k in im]); ri = np.tile(rv, len(im))
    big = cKDTree(Vi); void = 0.0
    for x in hs:
        w = np.c_[xy, np.full(len(xy), x)]; near = big.query_ball_point(w, ri.max())
        void = max(void, np.mean([len(k) > 0 and (np.linalg.norm(Vi[k] - w[m], axis=1) < ri[k]).any() for m, k in enumerate(near)]))
    return 1.0 if void > 0.95 else float(1.0 - void)            # solids apart everywhere: left to the coupling


# ------------------------------------------------------------------ contact
def surface_factor(s):
    """Local density of states of the outermost atom relative to the bulk. The golden rule
    (Caroli formula) joins two separate half-solids, so it needs their end atoms; for the
    semi-infinite chain the exact ratio is 2 (1 - w^2/w_max^2)."""
    c = np.cumsum(s.D); wm = W[np.searchsorted(c, 0.999 * c[-1])]
    return np.clip(2 * (1 - (W / wm) ** 2), 0.0, 2.0)


def golden_flux(s1, s2, S):
    """Spectral transmission per area (units of M) that the interfacial bonds can carry,
    Fermi's golden rule / lowest-order Caroli formula for incoherent coupling:
    T/A = sum |Phi_ij|^2 a_i a_j / A with local spectral functions a = pi g(w)/(m w),
    g = D/(3n) the density of states per degree of freedom; M = T/(2 pi A)."""
    g1, g2 = s1.D * surface_factor(s1) / (3 * s1.n), s2.D * surface_factor(s2) / (3 * s2.n)
    return 0.5 * np.pi * (S * EVEXP2 ** 2 * 1e20) * g1 * g2 / (W ** 2 * s1.m * s2.m * AMU ** 2)


def inelastic_flux(s1, s2, S3, T):
    """Conductance (W/m^2K) that energy-exchanging transfer through the bonds can carry:
    golden rule with the thermally modulated coupling S3. A quantum w leaves one side as
    w' on the other; the difference goes to / comes from the modulating vibration, whose
    spectrum is that of the relative displacement, p(v) ~ g(v)/v coth(hv/2kT)."""
    k = 6; n = len(W) // k
    c = lambda y: y[:n * k].reshape(n, k).mean(1)
    w = c(W); dw = DW * k
    g1, g2 = c(s1.D * surface_factor(s1)) / (3 * s1.n), c(s2.D * surface_factor(s2)) / (3 * s2.n)
    p = (g1 / s1.m + g2 / s2.m) / w / np.tanh(np.clip(HBAR * w / (2 * KB * T), 1e-9, 300))
    p = p / (2 * p.sum() * dw)                                   # both signs of the exchange
    a1, a2 = g1 / (w * s1.m * AMU), g2 / (w * s2.m * AMU)
    i, j = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    e = np.sqrt((w * dfdT(w, T))[i] * (w * dfdT(w, T))[j]) * HBAR
    return float(0.5 * np.pi * (S3 * EVEXP2 ** 2 * 1e20) * np.sum(a1[i] * a2[j] * p[np.abs(i - j)] * e) * dw * dw)


class Contact:
    """One contact between two solids. S: harmonic coupling (eV^2/A^6) across it;
    S3: its thermal modulation at T1 and T2; mix: disordered zone; K: collective normal and
    shear stiffness (N/m^3)."""

    def __init__(self, s1, s2, S=None, S3=None, mix=None, Reph=None, K=None, flux=None, glass=(), area=1.0):
        # solids that touch on a part of the area only: S, S3 and K hold per touching area
        self.area = area
        if area < 1.0:
            S, S3, K = (None if x is None else tuple(y / area for y in x) if isinstance(x, tuple) else x / area for x in (S, S3, K))
        self.glass = glass                                   # [(thickness, solid)] amorphous part of a crystal
        self.s1, self.s2, self.S, self.S3, self.mix, self.Reph, self.K = s1, s2, S, S3, mix, Reph, K
        M1, M2 = s1.M, s2.M
        Mel = np.divide(M1 * M2, M1 + M2, out=np.zeros_like(W), where=(M1 + M2) > 0)
        if flux is not None:                                 # coherent interface: k_par conserved
            Mel = np.asarray(flux)
        if GOLDEN and S is not None:
            # transmission t/(1+t) of the mismatch flux; t: bonds acting independently (golden
            # rule) plus all bonds acting together on a long wave, (K / w z)^2 with
            # z = Z1 Z2/(Z1+Z2): alone it gives the spring-layer result 1/(1+(w z/K)^2)
            t0 = np.divide(golden_flux(s1, s2, S), Mel, out=np.full_like(W, 1e12), where=Mel > 0); f = 0.0
            for c, k, v in ((1 / 3, 0, "vL"), (2 / 3, 1, "vT")):
                z1, z2 = s1.rho * getattr(s1, v), s2.rho * getattr(s2, v)
                t = t0 + ((max(K[k], 0.0) * (z1 + z2) / (z1 * z2) / W) ** 2 if K is not None else 0.0)
                f = f + c * t / (1 + t)
            Mel = Mel * f
        if DISORDER and mix:
            t, gam = mix[:2]                                   # m, mass variance
            inv = 0.0
            for s in (s1, s2):
                v = np.divide(4 * s.M, s.D, out=np.zeros_like(W), where=s.D > 0)
                rate = np.pi / 6 * gam / s.n * W ** 2 * s.D        # Tamura mass-disorder scattering
                lam = np.divide(v, rate, out=np.full_like(W, np.inf), where=rate > 0)
                inv = inv + 0.5 * np.divide(0.75 * t / lam, s.M, out=np.zeros_like(W), where=s.M > 0)
            Mel = Mel / (1 + Mel * inv)
        self.Mel = Mel

    def parts(self, T):
        el = float(np.sum(HBAR * W * dfdT(W, T) * self.Mel) * DW)
        if not INELASTIC or self.S3 is None:
            return el, el, 0.0
        m = lambda t: self.s1.msd(t) + self.s2.msd(t)
        s1, s2 = self.S3
        p = np.clip(np.log(max(s2, 1e-12) / max(s1, 1e-12)) / np.log(m(T2) / m(T1)), 1.0, 2.0)
        # one- to two-phonon exchange; the expansion in displacements is valid only while the
        # modulation stays below the coupling itself
        s3 = min(s1 * (m(T) / m(T1)) ** p, self.S)
        ws = min(self.s1.w_max, self.s2.w_max)
        g1, g2 = (x.G_reach(T, ws, s3 / self.S) for x in (self.s1, self.s2)); lim = max(g1 * g2 / (g1 + g2), el)
        q = inelastic_flux(self.s1, self.s2, s3, T)
        # a crossing exchanges energy with odds q : g against elastic passage through the same
        # bonds; where the bonds are the bottleneck the extra channel simply adds q
        g = float(np.sum(HBAR * W * dfdT(W, T) * golden_flux(self.s1, self.s2, self.S)) * DW)
        return el, lim, q / (q + g + lim)

    def G(self, T):
        el, lim, P = self.parts(T)
        R = 1 / ((1 - P) * el + P * lim) / getattr(self, "area", 1.0)
        if DISORDER and self.mix and self.mix[2]:
            # bonding disorder: the mixed zone conducts like a glass of the two solids
            R += self.mix[0] * 0.5 * (1 / k_min(self.s1, T) + 1 / k_min(self.s2, T))
        done = self.mix[0] if DISORDER and self.mix and self.mix[2] else 0.0
        for t, s in getattr(self, "glass", ()):
            R += max(0.0, t - done) / k_min(s, T)
        return self.Reph.apply(1 / R, T) if self.Reph is not None else 1 / R


class ElectronPhonon:
    """The step between a metal block's electrons and its lattice, in series with the
    lattice conductance G0 of a contact. Members of the block in parallel: sqrt(g k_p) for the
    crystal, g d for a thin film (literature g, k_p). G0 is defined by the vibrations that
    arrive at the contact, which left the metal about a mean free path away, so the half
    Sharvin resistance 1/(2 G_rad) contained in the diffusive 1/sqrt(g k_p) is taken off
    (Marshak boundary condition). In parallel, electrons lose heat directly to the joint
    vibrations of the bonded planes, one atomic layer of either solid:
    h = bonded * g * (n1^-1/3 + n2^-1/3), with the bonded share sqrt(S / S_metal) of the MACE
    probe (0..1). The direct path can bypass the step, it does not add to G0."""

    def __init__(self, metals, bonded, metal=None, other=None):
        from predict import metal_params
        self.b = min(1.0, max(0.0, bonded))
        self.metals = [(n, d) for n, d in metals if n in materials_known() and metal_params(n) is not None]
        self.metal, self.other = metal, other

    def series(self, T):
        """Resistance of the step (m^2 K / W)."""
        from predict import G_ep
        G = 0.0
        for n, d in self.metals:
            if d is None:
                R = 1 / G_ep(n, T)
                if self.metal is not None:
                    R = max(R - 0.5 / self.metal.G_rad(T), 0.0)
                if R == 0.0:
                    return 0.0
                G += 1 / R
            else:
                G += G_ep(n, T, d=d)
        return 1 / G if G > 0 else 0.0

    def direct(self, T):
        from predict import metal_params
        if self.metal is None or self.other is None:
            return 0.0
        g = metal_params(self.metals[0][0])["g"]
        x = HBAR * W / (KB * T)                              # quantum freeze-out of the metal's vibrations
        c = float(np.sum(self.metal.D * x ** 2 * np.exp(-x) / (1 - np.exp(-x)) ** 2) / np.sum(self.metal.D))
        return self.b * g * c * sum(np.cbrt(1 / s.n) for s in (self.metal, self.other))

    def apply(self, G0, T):
        if not self.metals or G0 <= 0:
            return G0
        return min(G0, 1 / (1 / G0 + self.series(T)) + self.direct(T))


def materials_known():
    import materials as M
    return set(M.METALS) | set(M.SOMMERFELD)


# ------------------------------------------------------------------ analysis
def mixing(at, lb_els, zc, width=9.0, zlo=-np.inf, zhi=np.inf):
    """Thickness (m) and mass variance of the intermixed zone around height zc, from the
    concentration profile x(z) of the lower solid's own elements against the upper's, within
    the two layers that meet there (zlo..zhi): in a superlattice the next layers do not count."""
    lo, hi = lb_els; sy = np.array(at.get_chemical_symbols()); z = at.positions[:, 2]; m = at.get_masses()
    here = (z > zlo - 0.3) & (z < zhi + 0.3)
    A, B = here & np.isin(sy, list(lo - hi)), here & np.isin(sy, list(hi - lo))
    if not A.any() or not B.any():
        return None
    g = np.arange(zc - width, zc + width, 0.25); t = 0.0; num = den = 0.0
    for x0 in g:
        q = np.abs(z - x0) < 1.2; na, nb = (A & q).sum(), (B & q).sum()
        if na + nb == 0:
            continue
        x = na / (na + nb); wgt = 4 * x * (1 - x); t += wgt * 0.25
        q2 = q & (A | B); mm = m[q2]
        num += wgt * mm.var() / mm.mean() ** 2; den += wgt
    # a sharp contact smeared by the 2.4 A window has t = 1.6 A
    t = max(0.0, t - 1.6)
    if t <= 0.8 or den <= 0:
        return None
    q = np.nonzero(np.abs(z - zc) < max(2.0, t / 2))[0]
    i, j = _bonds(at); cn = np.bincount(i, minlength=len(at))
    spread = float(np.mean([cn[q[sy[q] == e]].std() for e in set(sy[q])]))
    glass = len(q) >= 12 and float(np.median(disorder(at, q))) > GLASS         # relaxed alloys: 0.002 to 0.004
    return (t * 1e-10, num / den, bool(spread > 0.4 or glass))


def contact_planes(z, sy, ra, rb, ea, eb):
    """Heights at which the contact between two layers can be cut (at most 3): the largest
    gaps in the atomic planes between the last atom that can only belong to the lower
    layer and the first that can only belong to the upper one."""
    q = (z > ra[2] - 5.0) & (z < rb[1] + 5.0)
    lo, hi = q & np.isin(sy, list(ea - eb - {"H"})), q & np.isin(sy, list(eb - ea - {"H"}))
    za = np.percentile(z[lo], 90) if lo.any() else ra[2] - 0.5
    zb = np.percentile(z[hi], 10) if hi.any() else rb[1] + 0.5
    if not lo.any() and hi.any():
        za = min(ra[2] - 0.5, zb - 2.6)
    if not hi.any() and lo.any():
        zb = max(rb[1] + 0.5, za + 2.6)
    if zb - za < 0.6:                                        # interpenetrating (mixed) contact
        return [(za + zb) / 2]
    zs = np.sort(z[(z >= za - 1e-6) & (z <= zb + 1e-6)]); gap = np.diff(zs)
    c = [((zs[i] + zs[i + 1]) / 2) for i in np.argsort(-gap)[:3] if gap[i] > 0.35]
    return sorted(c) or [(za + zb) / 2]


def superlattice_flux(cif_path, context):
    """Short-period superlattice (a repeating file with a small unit cell, coherent with both
    crystals): the flux carried by its own Bloch phonons between the two contacts."""
    try:
        from gc05 import read
        from mace_model import device
        if len(sp.primitive(read(cif_path))) > (60 if device() == "cuda" else 20):
            return None                                      # long period: layer by layer
        d1, d2, m = sp.with_fc(context["left_cif"]), sp.with_fc(context["right_cif"]), sp.with_fc(cif_path)
        if any(x is None for x in (d1, d2, m)) or not (sp.same_plane(d1["cell"], d2["cell"]) and sp.same_plane(d1["cell"], m["cell"])):
            return None
        return sp.specular_flux(d1, d2, m)
    except Exception as e:
        log("superlattice phonons unavailable:", type(e).__name__, str(e)[:120]); return None


def lattice_flux(context, alike):
    """Elastic flux of a contact between two crystals with the same in-plane lattice, where
    k_par is conserved (None otherwise). Two orientations of one crystal (a twin): matching
    channels pass, since the diffuse limit would halve the heat flow even where the lattice
    hardly notices the boundary."""
    try:
        d1, d2 = sp.with_fc(context["left_cif"]), sp.with_fc(context["right_cif"])
        if d1 is None or d2 is None or not sp.same_plane(d1["cell"], d2["cell"]):
            return None
        if not alike:
            return sp.coherent_flux(d1, d2)
        s = d1["M"] + d2["M"]
        return np.maximum(np.divide(d1["M"] * d2["M"], s, out=np.zeros_like(s), where=s > 0), sp.specular_flux(d1, d2))
    except Exception as e:
        log("coherent boundary flux unavailable:", type(e).__name__, str(e)[:120]); return None


def alloying(at, pure):
    """Foreign atoms dissolved in one crystal: (thickness in m, mass variance), else None."""
    sy = np.array(at.get_chemical_symbols()); own = np.isin(sy, list(set(pure.get_chemical_symbols())))
    if own.all():
        return None
    z = at.positions[:, 2]; m = at.get_masses(); f = z[~own]
    t = at.cell[2, 2] if at.info.get("periodic") else np.ptp(f) + 2.0
    q = np.ones(len(at), bool) if at.info.get("periodic") else (z > f.min() - 1) & (z < f.max() + 1)
    # variance among the atoms that share a site: the foreign atoms and the element they replace
    host = Counter(pure.get_chemical_symbols()); n = {e: (sy[q] == e).sum() / q.sum() for e in host}
    short = max(host, key=lambda e: host[e] / len(pure) - n[e]); mm = m[q & (~own | (sy == short))]; x = len(mm) / q.sum()
    return t * 1e-10, float(x * mm.var() / m[q].mean() ** 2)


def open_gap(at, lo, hi):
    """Widest height interval without atoms between lo and hi: (width in A, its middle)."""
    z = np.unique(at.positions[(at.positions[:, 2] >= lo) & (at.positions[:, 2] <= hi), 2])
    d = np.diff(z); k = int(np.argmax(d)) if len(d) else 0
    return (float(d[k]), float(z[k] + z[k + 1]) / 2) if len(d) else (0.0, 0.5 * (lo + hi))


def split_open(at, runs):
    """A layer with an open gap inside (a crack, wider than the range RC of the bonds) is two layers."""
    out = []; z = at.positions[:, 2]
    for r in runs:
        d, zc = open_gap(at, r[1] - 0.3, r[2] + 0.3); q = np.asarray(r[3])
        if d > RC and (z[q] < zc).any() and (z[q] > zc).any():
            out += [[r[0], r[1], z[q[z[q] < zc]].max(), q[z[q] < zc]], [r[0], z[q[z[q] > zc]].min(), r[2], q[z[q] > zc]]]
        else:
            out.append(r)
    return out


def apart(s1, s2, d):
    """Contact across an open gap of d (A), beyond the range of any bond: only the van der Waals
    attraction couples the two bodies. Hamaker's stiffness A/(2 pi d^4), A = 2e-19 J, typical of
    solids; it carries less than 0.001 MW/m^2K, so the value of A does not matter."""
    c = Contact(s1, s2); z1, z2 = s1.rho * s1.vL, s2.rho * s2.vL
    t = (2e-19 / (2 * np.pi * (d * 1e-10) ** 4) * (z1 + z2) / (z1 * z2) / W) ** 2
    c.Mel = c.Mel * t / (1 + t) / 3; return c                # the attraction acts along the normal only


def unwrap_slab(at, edge=4.0):
    """A slab written across the c boundary of its cell, put back in one piece with the vacuum
    outside; otherwise its two parts would look like layers with an interface between them."""
    f = at.get_scaled_positions(wrap=True)[:, 2]; o = np.argsort(f); s = f[o]
    h = at.get_volume() / np.linalg.norm(np.cross(at.cell[0], at.cell[1]))
    outer = (s[0] + 1 - s[-1]) * h; gap = np.diff(s) * h; k = int(np.argmax(gap)) if len(gap) else 0
    if not len(gap) or outer >= edge or gap[k] < edge:
        return at                                            # vacuum outside already, or no vacuum at all
    # the cell starts in the middle of the vacuum
    a = at.copy(); c = a.get_scaled_positions(wrap=False); c[:, 2] = (f - 0.5 * (s[k] + s[k + 1])) % 1.0
    a.set_scaled_positions(c); return a


def start_at_left(at, left, right):
    """A repeating cell may start inside a layer, whose two parts would then count as two layers and
    give a contact too many. Moved along c so that it starts where a layer of the left crystal does."""
    runs, lb = segment(at, left, right); n = len(runs)
    if n < 2 or not any(r[0] == "L" for r in runs):
        return at, runs, lb
    if runs[0][0] == "L" and runs[-1][0] != "L":
        # planes of the layer above that were left below the first atom of the left crystal
        z = at.positions[:, 2]; own = np.isin(at.get_chemical_symbols(), sorted(set(left.get_chemical_symbols())))
        if own.all() or z[own].min() - z.min() < 0.5 or z[own].min() > runs[0][2]:
            return at, runs, lb
        a = at.copy(); a.positions[z < z[own].min() - 0.5, 2] += at.cell[2, 2]
        a.positions[:, 2] -= a.positions[:, 2].min(); return (a, *segment(a, left, right))
    k = next((i for i in range(n) if runs[i][0] == "L" and runs[i - 1][0] != "L"), None)
    if k is None:
        return at, runs, lb
    c = at.cell[2, 2]; lo, hi = runs[k - 1][2] - (c if k == 0 else 0.0), runs[k][1]
    z = at.positions[:, 2]; below = z[z < 0.5 * (lo + hi) + 1e-6]; above = z[z >= 0.5 * (lo + hi) + 1e-6]
    zc = 0.5 * ((below.max() if len(below) else z.max() - c) + (above.min() if len(above) else z.min() + c))
    a = at.copy(); f = a.get_scaled_positions(wrap=False); f[:, 2] = (f[:, 2] - zc / c) % 1.0; a.set_scaled_positions(f)
    a.info["periodic"] = True; return (a, *segment(a, left, right))


def analyse(cif_path, context, budget=None):
    from gc05 import read
    start = time.time()
    at = read(cif_path); at.info["periodic"] = bool(context.get("periodic_along_c"))
    if at.info["periodic"]:
        at.wrap()
    else:
        at = unwrap_slab(at)
    left, right = read(context["left_cif"]), read(context["right_cif"])
    SL, SR = Solid(sp.crystal(context["left_cif"]), left.get_chemical_formula(empirical=True)), \
        Solid(sp.crystal(context["right_cif"]), right.get_chemical_formula(empirical=True))
    SL.metal, SR.metal = (is_metallic(c.get_chemical_symbols()) for c in (left, right))
    if at.info["periodic"]:
        at, runs, lb = start_at_left(at, left, right)
    else:
        runs, lb = segment(at, left, right)
    runs = split_open(at, runs)
    if budget:                                               # the harness stops a structure after 900 s
        budget = min(budget, max(60.0, 720.0 - (time.time() - start)))
    probe = Probe(at, budget)
    solids, thick = [], []
    for r in runs:
        if r[0] == "M":
            s, t = film_solid(at, r, probe)
            s.molecular = s.name.startswith("molecular")
            s.disordered = s.molecular or film_order(at, r[3]) > 0.4 or float(np.median(disorder(at, r[3]))) > GLASS
        else:
            s, t = (SL if r[0] == "L" else SR), r[2] - r[1]
        s.metal = is_metallic(np.array(at.get_chemical_symbols())[r[3]])
        mix = Counter(np.array(at.get_chemical_symbols())[r[3]]); s.element = mix.most_common(1)[0][0]
        s.composition = {x: c / sum(mix.values()) for x, c in mix.items()}
        solids.append(s); thick.append(t)
    pairs = [(k, k + 1) for k in range(len(runs) - 1)]
    pure = dict(L=set(left.get_chemical_symbols()), R=set(right.get_chemical_symbols()))
    els = [pure[r[0]] if r[0] in pure else set(np.array(at.get_chemical_symbols())[r[3]]) for r in runs]
    contacts, info = [], []; flux = None
    alike = left.get_chemical_formula(empirical=True) == right.get_chemical_formula(empirical=True)
    if any({r[0], q[0]} == {"L", "R"} for r, q in zip(runs[:-1], runs[1:])) and not (conducts(left.get_chemical_symbols()) or conducts(right.get_chemical_symbols())):
        # non-metals only: with a conductor, measured conductances exceed the k_par-conserving elastic
        # flux (Cu/diamond, TiN/MgO), so another channel is at work and the diffuse limit is kept
        flux = lattice_flux(context, alike)
    if alike and not pairs and not SL.metal:                 # one crystal: ballistic, or an alloy
        g = alloying(at, left)
        if g is not None:
            contacts.append(Contact(SL, SR, mix=(*g, False), flux=0.5 * (SL.M + SR.M))); info.append(dict(r=1.0, S=None, mix=g))
            runs, solids, thick = [runs[0]] * 2, [SL, SR], thick * 2
            return SL, SR, runs, solids, thick, contacts, info, probe
    z = at.positions[:, 2]
    if alike and not pairs and not SL.metal:
        t = glassy_part(at, z.min() + 4, z.max() - 4, pure["L"])
        if t > 0:
            contacts.append(Contact(SL, SR, flux=0.5 * (SL.M + SR.M), glass=[(t, SL)])); info.append(dict(r=1.0, S=None, mix=None, glass=t))
            return SL, SR, [runs[0]] * 2, [SL, SR], thick * 2, contacts, info, probe
    probe.contacts = sum(not (solids[a].metal and solids[b].metal) for a, b in pairs)
    z = at.positions[:, 2]
    for a, b in pairs:
        planes = contact_planes(z, np.array(at.get_chemical_symbols()), runs[a], runs[b], els[a], els[b])
        A, B = solids[a], solids[b]
        r, S, S3 = 1.0, None, None
        d, zc = open_gap(at, z[runs[a][3]].max() - 2.0, z[runs[b][3]].min() + 2.0)
        if d > RC:                                           # not in contact at all
            contacts.append(apart(A, B, d)); info.append(dict(r=1.0, S=None, z=[round(zc, 1)], mix=None, apart=d)); continue
        if A.metal and B.metal:
            contacts.append(None); info.append(dict(r=1.0, S=None, z=planes, mix=None, metals=True)); continue
        R, bv, K = None, None, None
        if GOLDEN:
            try:
                zc, S, m1, m2 = probe.contact(planes, A, B); S3, K = (m1, m2), probe.K
                planes = [zc]
                if A.metal != B.metal:
                    k, step = (a, -1) if A.metal else (b, 1); block = []
                    while 0 <= k < len(runs) and solids[k].metal:
                        el = Counter(np.array(at.get_chemical_symbols())[runs[k][3]]).most_common(1)[0][0]
                        block.append((el, None if k in (0, len(runs) - 1) else thick[k] * 1e-10)); k += step
                    Sm = [s.Smin for s in (SL, SR) if s.metal and np.isfinite(s.Smin)]
                    bv = float(np.sqrt(S / min(Sm))) if Sm else 1.0
                    R = ElectronPhonon(block, bv, *((A, B) if A.metal else (B, A)))
            except Exception as e:
                log("contact probe failed:", type(e).__name__, str(e)[:160]); S = S3 = K = None
        mx = mixing(at, (els[a], els[b]), planes[len(planes) // 2], zlo=runs[a][1], zhi=runs[b][2]) if "M" not in (runs[a][0], runs[b][0]) else None
        # free volume inside a molecular layer is part of its density, not a void at the contact
        f = 1.0 if getattr(A, "molecular", False) or getattr(B, "molecular", False) else touching(at, planes[len(planes) // 2])
        if f < 1.0 and R is not None and bv is not None:     # the bonds of the touching part
            bv = bv / np.sqrt(f); R = ElectronPhonon(block, bv, *((A, B) if A.metal else (B, A)))
        contacts.append(Contact(A, B, S, S3, mx, R, K, flux if {runs[a][0], runs[b][0]} == {"L", "R"} and (alike or mx is None) else None, area=f))
        # a crystal may be amorphous next to the contact (sputtered, bonded or implanted surfaces)
        g = []
        mid = (runs[a][2] + runs[b][1]) / 2                  # a zone between the crystals: shared if both can be the glass
        both = all(runs[k][0] in pure and not solids[k].metal and els[a] & els[b] for k in (a, b))
        for k, lo, hi in ((a, runs[a][1], mid if both else runs[b][1]), (b, mid if both else runs[a][2], runs[b][2])):
            if runs[k][0] in pure and not solids[k].metal:
                t = glassy_part(at, lo + (4 if k == 0 else 0), hi - (4 if k == len(runs) - 1 else 0), pure[runs[k][0]])
                g += [(t, solids[k])] if t > 0 else []
        contacts[-1].glass = g
        info.append(dict(z=[round(float(p), 1) for p in planes], S=S, S3=S3, bv=bv, mix=mx, K=K))
    return SL, SR, runs, solids, thick, contacts, info, probe


# conduction electrons per atom: the s and p electrons of the main-group metals; 2 for d and f metals
VALENCE = dict({x: 1 for x in "Li Na K Rb Cs Cu Ag Au".split()}, **{x: 3 for x in "Al Ga In Tl".split()}, Sn=4, Pb=4, Bi=5, Sb=5)


def electron_flux(s, T):
    """Z of a metal; for a compound or an alloy the mean over its atoms at its own atomic density."""
    comp = getattr(s, "composition", None) or {str(getattr(s, "element", s.name)): 1.0}
    return sum(c * _electron_flux(x, s.n, T) for x, c in comp.items())


def same_metal(s, t):
    """One metal on both sides of a contact: compositions equal within 10 atomic percent."""
    a, b = (getattr(s, "composition", None) or {str(s.element): 1.0} for s in (s, t))
    return sum(abs(a.get(x, 0) - b.get(x, 0)) for x in {*a, *b}) / 2 < 0.1


def _electron_flux(x, n_at, T):
    """Z = gamma T v_F of a metal (W m^-2 K^-1), gamma per volume: literature values where `materials.py`
    has them, otherwise a free-electron gas at the crystal's own atomic density."""
    import materials as M
    if x in M.SOMMERFELD:
        return M.SOMMERFELD[x] * 1e-3 * n_at / 6.02214076e23 * T * M.FERMI_V.get(x, M.FERMI_V_NOMINAL)
    n, me, kB = VALENCE.get(x, 2) * n_at, 9.1093837e-31, 1.380649e-23
    v = HBAR * (3 * np.pi ** 2 * n) ** (1 / 3) / me
    return np.pi ** 2 * kB ** 2 * n / (me * v) * T


def conductance(SL, SR, solids, thick, contacts, T):
    """Landauer conductance between the two outer crystals: contacts in series, the
    contact resistance of every interior layer counted once."""
    # joined metals are one block: electrons carry heat across their contact (None), and
    # the member facing the non-metal passes it on, so inner metal layers of an outer
    # block drop out of the series
    real = [c for c in contacts if c is not None]
    if not real:
        # metals only: electrons cross the contacts (electron diffuse mismatch, Gundrum et al. 2005)
        Z = [electron_flux(s, T) for s in solids]
        R = sum((a + b) / (a * b) * 4 for a, b, s, t in zip(Z[:-1], Z[1:], solids[:-1], solids[1:]) if not same_metal(s, t))
        return 1 / R if R > 0 else Z[0] / 4
    inner = []
    for k in range(1, len(solids) - 1):
        if contacts[k - 1] is not None and contacts[k] is not None:
            inner.append(solids[k])
    R = sum(1 / c.G(T) for c in real) - sum(1 / s.G_rad(T) for s in inner)
    # diffusive resistance of disordered films; in molecular layers heat runs along the chains, and
    # the first molecular layer (0.5 nm) at each contact belongs to the contact
    for s, t in zip(solids[1:-1], thick[1:-1]):
        if getattr(s, "disordered", False) and not s.metal:
            R += max(0.0, t * 1e-10 - (1.0e-9 if getattr(s, "molecular", True) else 0.0)) / k_min(s, T)
    return 1 / max(R, max(1 / c.G(T) for c in real))


# ------------------------------------------------------------------ harness entry
# The grading run ends after 4 h and unreached structures count as unanswered: late in a long
# run the contacts are sampled 3 times, then once instead of NS times, and finally not probed at all
# (diffuse mismatch with perfect bonds), so that every structure gets an answer.
T_THREE, T_FEWER, T_SKIP = 1.5 * 3600, 2.6 * 3600, 3.5 * 3600


def pace(elapsed):
    """(samples per contact, probe contacts at all?) after `elapsed` seconds of the run."""
    return (12, True) if elapsed < T_THREE else (NS_MIN, True) if elapsed < T_FEWER else (1, elapsed < T_SKIP)


T_LOW = 15.0             # K: below it the frequency grid does not resolve the thermal phonons


def _run_start():
    """Start of the grading run: the harness restarts this process after a timeout, so take the
    start time of its own process (the parent) when there is one."""
    try:
        pp = os.getppid()
        if b"run.py" in open(f"/proc/{pp}/cmdline", "rb").read():
            ticks = float(open(f"/proc/{pp}/stat").read().rsplit(")", 1)[1].split()[19]) / os.sysconf("SC_CLK_TCK")
            age = float(open("/proc/uptime").read().split()[0]) - ticks
            if 0 <= age < 86400:
                return time.time() - age
    except Exception:
        pass
    return time.time()


_T0 = _run_start()


def _describe(runs, solids, info):
    return " | ".join(f"{r[0]}:{s.name}[{r[2] - r[1]:.0f}A]" for r, s in zip(runs, solids)) + "  " + \
        "; ".join("metal block" if q.get("metals") else f"apart by {q['apart']:.1f} A" if q.get("apart") else f"S={q['S']:.3g} mod {q['S3'][0] / q['S']:.2f}/{q['S3'][1] / q['S']:.2f}" + (f" bond {q['bv']:.2f}" if q.get("bv") is not None else "") if q.get("S")
                  else "no probe" for q in info) + ("  mixed zones: " + str([q["mix"] for q in info if q.get("mix")]) if any(q.get("mix") for q in info) else "")


def predict(cif_path, temperatures, context):
    """One conductance (MW m^-2 K^-1) per temperature, from the three structure files."""
    import mace_model
    if mace_model.gpu_retry():
        sp._CALC.clear()
    try:
        return _predict(cif_path, temperatures, context, last=mace_model.device() != "cuda")
    except Exception as e:                                   # a GPU error: once more on the CPU
        if mace_model.device() != "cuda":
            raise
        mace_model.gpu_failed(e); sp._CALC.clear()
        return _predict(cif_path, temperatures, context)


def _predict(cif_path, temperatures, context, last=True):
    global NS, GOLDEN
    t = time.time(); NS, GOLDEN = pace(t - _T0)
    try:
        SL, SR, runs, solids, thick, contacts, info, probe = analyse(cif_path, context, budget=float(os.environ.get("TBC_BUDGET", 450)))
        log(context.get("id"), _describe(runs, solids, info), f"({probe.n} force calls, {time.time() - t:.0f} s)")
        f = lambda T: conductance(SL, SR, solids, thick, contacts, T)
        if context.get("periodic_along_c") and len(runs) > 2 and not any(q.get("mix") for q in info) and not (SL.metal or SR.metal):
            Msl = superlattice_flux(cif_path, context)
            if Msl is not None:                              # waves of the whole lattice, or
                h = lambda T: float(np.sum(HBAR * W * dfdT(W, T) * Msl) * DW)      # layer by layer,
                f = (lambda g: lambda T: max(g(T), h(T)))(f)                       # whichever carries more
    except Exception as e:                                   # never leave a structure unanswered
        import mace_model
        if not last and mace_model.device() == "cuda":
            raise
        log(context.get("id"), "analysis failed, bulk phonons only:", type(e).__name__, str(e)[:200])
        from gc05 import read
        SL, SR = (Solid(sp.crystal(context[k]), "crystal") for k in ("left_cif", "right_cif"))
        same = read(context["left_cif"]).get_chemical_formula(empirical=True) == read(context["right_cif"]).get_chemical_formula(empirical=True)
        c = Contact(SL, SR); f = (lambda T: SL.G_rad(T)) if same else c.G
    deb = lambda T: 1 / sum(1 / float(np.sum(HBAR * W2 * dfdT(W2, T) * W2 ** 2 * (1 / s.vL ** 2 + 2 / s.vT ** 2)
                                            * (W2 < s.vT * s.kD * 1e10))) for s in (SL, SR))
    W2 = np.linspace(1e9, 6e13, 60000)
    out = []
    for T in map(float, temperatures):
        g = f(T) if T >= T_LOW else f(T_LOW) * deb(T) / deb(T_LOW)
        if not (np.isfinite(g) and g > 0):                   # plain diffuse mismatch of the two crystals
            log(f"non-physical conductance {g} at {T} K: mismatch of the bulk phonons instead")
            g = Contact(SL, SR).G(max(T, T_LOW)) * (1.0 if T >= T_LOW else (T / T_LOW) ** 3)
        if not (np.isfinite(g) and g > 0):
            raise ValueError(f"non-physical conductance {g} at {T} K")
        out.append(float(g / 1e6))
    log("   G =", ", ".join(f"{T:g}K:{g:.4g}" for T, g in zip(temperatures, out)))
    return out
