"""Grand Challenge 05 harness adapter: structure files -> layer stack -> frozen model.

    from gc05 import predict
    predict("interface.cif", [100, 300, 700],
            dict(left_cif="left.cif", right_cif="right.cif", periodic_along_c=False))

The harness supplies, for every structure, the interface file (P1, orthogonal
cell, heat flow along c) and one period of each of the two crystals in the
interface's sideways cell. Nothing about the structure's name, origin or
measured conductance is used.

1. Each crystal file is identified by what is in it: reduced composition,
   atomic density and stacking period along c. A crystal of the materials
   library (materials.CRYSTALS) with the same composition, a density within 15%
   and a lattice period along one of its tabulated interface normals within 7%
   of the file's c length is used with its cached MACE-OMAT-0 phonons (the
   file's crystal is strained to the interface's sideways cell; the model works
   with the relaxed crystal). Any other crystal is taken from the file itself:
   its phonons are computed with MACE-OMAT-0 (materials.register_structure,
   normal = c), and its element-level inputs (electron-phonon coupling of a
   metal, Born charges of a polar crystal) are those of the library material
   of the same composition or element, when there is one.
2. The interface file is scanned for atoms of elements that belong to neither
   crystal. They form the interlayers, ordered along c:
     * H bonded (< 1.8 A) to an atom of a crystal: termination of that crystal's
       surface (an H-passivated surface binds a molecular layer by dispersion only);
     * C/H/O/N/F/S together with carbon: a molecular (polymer) layer, described
       by the library polymer (PMMA);
     * one metallic element: a metal film (thickness = extent along c plus one
       atomic layer);
     * other elements: an inorganic film, the library amorphous solid or crystal
       of the same composition (with the atoms of the crystals in its extent).
3. The stack left | interlayers | right goes through the same resistance
   network as the command line (predict.network): phonon interface conductances
   of the frozen model, electron-phonon coupling of metal blocks, electron
   channel at metal/metal contacts, film resistances t/k.

4. Two crystals in direct contact: atoms on the wrong side of the best dividing
   plane are counted; half a monolayer or more makes the interface intermixed
   (not atomically sharp), which closes the inelastic channel of the frozen
   model (Interface(sharp=False); Li et al. 2022 tie the >400 K rise to sharp
   interfaces).

Conventions (no information on growth is supplied, so they follow the structure):
   * metal/non-metal contacts scatter diffusely (epitaxial=False); coherent
     non-metal pairs keep the partly specular channel (lattice coincidence),
     as in the command line;
   * a molecular layer's contact conductances include its first molecular
     layer on each side (~0.5 nm, the size of a monomer), so its diffusive bulk
     resistance counts only the thickness beyond those: max(0, t - 1 nm) / k;
   * the same crystal on both sides with nothing in between: the ballistic
     (radiation-limit) conductance of that crystal, as the harness defines it;
   * below 20 K the phonon frequency grid (0.075 THz bins) does not resolve the
     thermal phonons: G(T) = G(20 K) G_D(T) / G_D(20 K), with G_D the Debye-model
     DMM conductance of the two crystals (MACE sound velocities): ~T^3 at the
     lowest temperatures, flatter for soft crystals.
"""
import io, math, os, re, sys, warnings
from collections import Counter
from functools import reduce

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
for _cat in (DeprecationWarning, FutureWarning, UserWarning):
    warnings.filterwarnings("ignore", category=_cat, module=r"(torch|e3nn|mace|ase|phonopy|spglib|numpy)(\.|$)")

import materials as M                      # noqa: E402
from materials import CRYSTALS, AMORPHOUS  # noqa: E402
from model import Side                     # noqa: E402
from predict import load_params, network, interface, bonding_for, is_metal  # noqa: E402

NAME = "Mishra & Senthilkumar: MACE-OMAT-0 phonon interface model (frozen)"

ORGANIC = {"H", "C", "N", "O", "F", "S"}
METALLIC = set(M.SOMMERFELD) | set(M.OXIDE_DHF_PER_O) | {
    "Li", "Na", "K", "Rb", "Cs", "Be", "Mg", "Ca", "Sr", "Ba", "Sc", "Y", "Zr", "Hf", "V", "Nb", "Cr", "Mn",
    "Fe", "Re", "Os", "Rh", "Ir", "Pd", "Zn", "Cd", "Hg", "In", "Tl", "Sn", "Pb", "Bi", "La", "Ce"}
H_BOND = 1.8              # A: H termination bond to a crystal surface atom
MOLECULAR_CONTACT = 1.0e-9  # m: first molecular layer on each side (2 x 0.5 nm), part of the contacts
PERIOD_TOL = 0.07
DENSITY_TOL = 0.15
T_LOW = 20.0              # K: below it, the Debye T^3 limit from G(T_LOW)

P = load_params()
_ID_CACHE = {}


def log(*a):
    print("[gc05]", *a, flush=True)


# ---------------------------------------------------------------- reading
def read(path):
    """Structure file -> ase.Atoms. Fast path for the harness's P1 CIFs."""
    try:
        return _read_p1_cif(path)
    except Exception:
        from ase.io import read as aread
        return aread(path)


def _read_p1_cif(path):
    from ase import Atoms
    txt = open(path).read()
    par = {}
    for k in ("a", "b", "c", "alpha", "beta", "gamma"):
        m = re.search(r"_cell_(?:length|angle)_" + k + r"\s+([-0-9.eE]+)", txt)
        par[k] = float(m.group(1))
    lines = txt.splitlines()
    i = next(j for j, l in enumerate(lines) if l.strip().startswith("_atom_site_"))
    cols = []
    while lines[i].strip().startswith("_atom_site_"):
        cols.append(lines[i].strip()); i += 1
    ci = {c: n for n, c in enumerate(cols)}
    sym_col = ci.get("_atom_site_type_symbol", ci.get("_atom_site_label"))
    fx, fy, fz = ci["_atom_site_fract_x"], ci["_atom_site_fract_y"], ci["_atom_site_fract_z"]
    sym, frac = [], []
    for l in lines[i:]:
        s = l.split()
        if not s or s[0].startswith(("_", "loop_", "#", "data_")):
            if sym:
                break
            continue
        if len(s) < len(cols):
            break
        sym.append(re.match(r"[A-Z][a-z]?", s[sym_col]).group(0))
        frac.append([float(re.sub(r"\(.*\)", "", s[c])) for c in (fx, fy, fz)])
    if not sym:
        raise ValueError("no atoms")
    from ase.geometry import cellpar_to_cell
    cell = cellpar_to_cell([par[k] for k in ("a", "b", "c", "alpha", "beta", "gamma")])
    return Atoms(sym, scaled_positions=np.array(frac), cell=cell, pbc=True)


# ---------------------------------------------------------------- crystals
def _reduced(counter):
    g = reduce(math.gcd, counter.values())
    return tuple(sorted((k, v // g) for k, v in counter.items()))


def _lib_composition(name):
    return _reduced(Counter(CRYSTALS[name]["build"]().get_chemical_symbols()))


def _period(cell, n, nmax=8):
    """Length of the shortest lattice vector parallel to n (A); inf if none small."""
    n = np.asarray(n, float); n /= np.linalg.norm(n)
    r = np.arange(-nmax, nmax + 1)
    ijk = np.array(np.meshgrid(r, r, r, indexing="ij")).reshape(3, -1).T
    v = ijk @ np.asarray(cell, float)
    L = np.linalg.norm(v, axis=1)
    par = (np.linalg.norm(np.cross(v, n), axis=1) < 1e-3 * np.maximum(L, 1e-9)) & (v @ n > 1e-6)
    return float(L[par].min()) if par.any() else np.inf


def identify(path):
    """(name, normal, how) for a crystal file whose c axis is the interface normal."""
    if path in _ID_CACHE:
        return _ID_CACHE[path]
    at = read(path)
    comp = _reduced(Counter(at.get_chemical_symbols()))
    c_len = float(at.cell.lengths()[2])
    dens = len(at) / at.get_volume()
    best = None
    for name in CRYSTALS:
        try:
            if _lib_composition(name) != comp:
                continue
        except Exception:
            continue
        ref = CRYSTALS[name]["build"]()
        rdens = len(ref) / ref.get_volume()
        if abs(dens / rdens - 1) > DENSITY_TOL:
            continue
        s = (rdens / dens) ** (1 / 3)        # isotropic strain estimate
        for nm, nvec in CRYSTALS[name]["normals"].items():
            p = _period(ref.cell.array, nvec)
            for k in (1, 2, 3):              # the file may hold more than one period
                err = abs(c_len / (k * p * s) - 1)
                if err < PERIOD_TOL and (best is None or (k, err) < (best[3], best[0])):
                    best = (err, name, nm, k)
    if best is not None:
        res = (best[1], best[2], f"library crystal {best[1]}({best[2]}), period mismatch {100 * best[0]:.1f}%")
    else:
        name, nm = M.register_structure(path, "001")
        _inherit(name, comp)
        res = (name, nm, f"crystal from the file (composition {comp}); phonons computed with MACE-OMAT-0")
    _ID_CACHE[path] = res
    return res


def _inherit(name, comp):
    """Element-level inputs for a crystal taken from a file: those of the library
    material with the same composition (or the same element, for a metal)."""
    lib = None
    for n in CRYSTALS:
        if n != name and n in M.CRYSTALS and not n.startswith(("left_", "right_")):
            try:
                if _lib_composition(n) == comp:
                    lib = n; break
            except Exception:
                pass
    key = lib or (comp[0][0] if len(comp) == 1 else None)
    if key is None:
        return
    if lib and "nac" in CRYSTALS[lib]:
        CRYSTALS[name]["nac"] = CRYSTALS[lib]["nac"]
    for tab in (M.METALS, M.SOMMERFELD, M.LAMBDA_EP, M.FERMI_V, M.KP_EXTRA, M.OXIDE_DHF_PER_O, M.BULK_K, M.FILM_K):
        if key in tab and name not in tab:
            tab[name] = tab[key]


def ensure_phonons(name, normal):
    from phonons import CACHE, compute
    if name not in CRYSTALS:
        return
    path = os.path.join(CACHE, f"{name}.npz")
    if not os.path.exists(path):
        log(f"computing phonons of {name} with MACE-OMAT-0")
        compute(name)
    else:
        with np.load(path) as z:
            if f"M_{normal}" not in z.files:
                compute(name, force=True)


# ---------------------------------------------------------------- interlayers
def _element_film(el):
    """Library name for a film of one metallic element (None if unknown)."""
    if el in CRYSTALS:
        return el
    return None


def _layer_spacing(name):
    try:
        ref = CRYSTALS[name]["build"]()
        return float((ref.get_volume() / len(ref)) ** (1 / 3))
    except Exception:
        return 2.5


def _amorphous_or_crystal(comp):
    els = {e for e, _ in comp}
    if els == {"Si", "O"}:
        return "SiO2"
    if els == {"Al", "O"}:
        return "aAl2O3"
    for n in CRYSTALS:
        try:
            if _lib_composition(n) == comp:
                return n
        except Exception:
            pass
    return None


def interlayers(at, L_els, R_els):
    """Interlayers between the two crystals of an interface file.
    Returns (layers, terminated) with layers = [dict(name, t_m, z, what)] ordered
    along c and terminated = {"left": bool, "right": bool} (H-passivated surfaces)."""
    sy = np.array(at.get_chemical_symbols())
    z = at.positions[:, 2]
    host = set(L_els) | set(R_els)
    foreign = ~np.isin(sy, list(host))
    term = {"left": False, "right": False}
    if not foreign.any():
        return [], term
    groups = []
    fidx = np.nonzero(foreign)[0]
    fel = set(sy[fidx])
    from ase.neighborlist import neighbor_list
    nb_i, nb_j, nb_d = neighbor_list("ijd", at, 3.0)
    # H termination: foreign H bonded to a crystal atom
    used = np.zeros(len(at), bool)
    if "H" in fel:
        hmask = (sy[nb_i] == "H") & (nb_d < H_BOND)
        for h, k in zip(nb_i[hmask], nb_j[hmask]):
            if sy[k] in host and foreign[h]:
                used[h] = True
                side = "left" if (sy[k] in L_els and (sy[k] not in R_els or z[k] < np.median(z))) else "right"
                term[side] = True
    if "C" in fel:
        org = foreign & np.isin(sy, list(ORGANIC)) & ~used
        heavy = org & (sy != "H")
        if heavy.any():
            zl, zh = np.percentile(z[heavy], [1, 99])
            comp = Counter(sy[org])
            name = "PMMA"
            if comp.get("O", 0) == 0 or comp.get("N", 0) > 0:
                log(f"molecular layer {dict(comp)} described by the library polymer PMMA")
            t = max(0.0, (zh - zl) * 1e-10 - MOLECULAR_CONTACT)
            groups.append(dict(name=name, t_m=t, z=float(np.median(z[heavy])), mask=org.copy(),
                               what=f"molecular layer {dict(comp)}, {(zh - zl) / 10:.2f} nm"))
            used |= org
    for el in sorted(fel & METALLIC):
        m = foreign & (sy == el) & ~used
        if not m.any():
            continue
        name = _element_film(el)
        zl, zh = np.percentile(z[m], [1, 99])
        if name is None:
            log(f"metal film of {el}: not in the materials library; ignored")
            used |= m
            continue
        t = (zh - zl + _layer_spacing(name)) * 1e-10
        groups.append(dict(name=name, t_m=t, z=float(np.median(z[m])), mask=m.copy(), what=f"{el} film {t * 1e9:.2f} nm"))
        used |= m
    rest = foreign & ~used
    if rest.any():
        zl, zh = np.percentile(z[rest], [1, 99])
        # the film's other atoms: those bonded to its foreign atoms (e.g. the
        # cations of an oxide whose oxygen is the foreign element)
        bonded = np.zeros(len(at), bool)
        from ase.data import covalent_radii
        from ase.data import atomic_numbers as Z
        for i, j, d in zip(nb_i, nb_j, nb_d):
            if rest[i] and not rest[j] and d < covalent_radii[Z[sy[i]]] + covalent_radii[Z[sy[j]]] + 0.25:
                bonded[j] = True
        cations = Counter(sy[bonded])
        tot = sum(cations.values())
        keep = {e for e, n in cations.items() if tot and n >= 0.2 * tot}
        film = rest | (bonded & np.isin(sy, list(keep)) & (z >= zl - 2.0) & (z <= zh + 2.0))
        comp = _reduced(Counter(sy[film]))
        name = _amorphous_or_crystal(comp)
        if name is None and "O" in set(sy[rest]) and keep:
            # oxide whose stoichiometry is off in a thin slab: name it by its elements
            name = _amorphous_or_crystal(tuple(sorted({("O", 1)} | {(e, 1) for e in keep})))
        if name is None:
            log(f"interlayer of composition {comp}: no library solid; treated as part of the contact")
        else:
            t = (zh - zl + 2.0) * 1e-10
            groups.append(dict(name=name, t_m=t, z=float(np.median(z[rest])), mask=film,
                               what=f"{name} film {t * 1e9:.2f} nm ({dict(Counter(sy[film]))})"))
    groups.sort(key=lambda g: g["z"])
    return groups, term


def bonded_contact(at, mask_a, mask_b, slack=0.25):
    """True if an atom of group a is within covalent bonding distance
    (sum of covalent radii + slack) of an atom of group b."""
    from ase.neighborlist import neighbor_list
    from ase.data import covalent_radii
    if not mask_a.any() or not mask_b.any():
        return False
    i, j, d = neighbor_list("ijd", at, 3.2)
    num = at.get_atomic_numbers()
    sel = mask_a[i] & mask_b[j] & (num[i] != 1)          # heavy atoms of a (H bonds are terminations)
    return bool(np.any(d[sel] < covalent_radii[num[i[sel]]] + covalent_radii[num[j[sel]]] + slack))


def intermixing(at, L_els, R_els, left_file, right_file):
    """Atoms on the wrong side of the best dividing plane between the two
    crystals, in monolayers of the right crystal (0 for a sharp interface).
    Uses only elements that belong to one crystal; None if there are none."""
    sy = np.array(at.get_chemical_symbols()); z = at.positions[:, 2]
    lo = np.isin(sy, list(set(L_els) - set(R_els))); hi = np.isin(sy, list(set(R_els) - set(L_els)))
    if not lo.any() or not hi.any():
        return None
    zl, zh = np.sort(z[lo]), np.sort(z[hi])
    cands = np.unique(np.concatenate([zl, zh]))
    cands = cands[(cands >= np.median(zl)) & (cands <= np.median(zh))]
    if len(cands) == 0:
        return 0.0
    wrong = [(len(zl) - np.searchsorted(zl, c, side="right")) + np.searchsorted(zh, c, side="left") for c in cands]
    R = read(right_file)
    d = (R.get_volume() / len(R)) ** (1 / 3)                 # monolayer thickness ~ atomic size
    per_ml = len(R) / R.cell.lengths()[2] * d                 # atoms of one monolayer in the sideways cell
    return float(min(wrong) / per_ml)


INTERMIXED_ML = 0.5       # monolayers on the wrong side: an intermixed (not atomically sharp) interface


# ---------------------------------------------------------------- stack
def _physisorbed(a, b, na, nb):
    """Bond of a dispersion-only contact: the Au/PMMA bond-strength ratio
    (the computed physisorbed analogue), as for physisorbing metals without a scan."""
    from bonding import load_cache, Kref
    c = load_cache()
    r = c["Au_PMMA"]["K_n"] / Kref("Au", "PMMA")["K_n"]
    kr = Kref(a, b, na, nb)
    return ((r * kr["K_n"], r * kr["K_t"]), (kr["K_n"], kr["K_t"]))


def _dispersion_contact(a, b, na, nb):
    """Bond of a solid on an H-passivated crystal surface: dispersion only, with
    the absolute normal stiffness computed (MACE+D3 rigid-shift scan) for Cu on
    H-terminated diamond(111), K_n = 7.0e19 N/m^3; never stiffer than bulk-like."""
    from bonding import load_cache, Kref
    kr = Kref(a, b, na, nb)
    r = min(1.0, load_cache()["Cu_C_H"]["K_n"] / kr["K_n"])
    return ((r * kr["K_n"], r * kr["K_t"]), (kr["K_n"], kr["K_t"]))


def build(cif_path, context):
    L = identify(context["left_cif"]); R = identify(context["right_cif"])
    for n, nm, _ in (L, R):
        ensure_phonons(n, nm)
    L_els = set(read(context["left_cif"]).get_chemical_symbols())
    R_els = set(read(context["right_cif"]).get_chemical_symbols())
    at = read(cif_path)
    films, term = interlayers(at, L_els, R_els)
    sy = np.array(at.get_chemical_symbols())
    in_film = np.zeros(len(at), bool)
    for f in films:
        in_film |= f["mask"]
    zmid = np.median(at.positions[:, 2])
    m_left = np.isin(sy, list(L_els)) & ~in_film & ((at.positions[:, 2] < zmid) | ~np.isin(sy, list(R_els)))
    m_right = np.isin(sy, list(R_els)) & ~in_film & ((at.positions[:, 2] >= zmid) | ~np.isin(sy, list(L_els)))
    layers = [(L[0], L[1], None, "left", m_left)] + \
             [(f["name"], None, f["t_m"], f["what"], f["mask"]) for f in films] + \
             [(R[0], R[1], None, "right", m_right)]
    mix = intermixing(at, L_els, R_els, context["left_cif"], context["right_cif"]) if not films else None
    term["intermixed_ML"] = None if mix is None else round(mix, 2)
    sharp = mix is None or mix < INTERMIXED_ML
    ifs, contacts = [], []
    for (a, na, _, wa, ma), (b, nb, _, wb, mb) in zip(layers[:-1], layers[1:]):
        passivated = (wa == "left" and term["left"]) or (wb == "right" and term["right"])
        if "PMMA" in (a, b):
            mol, oth = (ma, mb) if a == "PMMA" else (mb, ma)
            if bonded_contact(at, mol, oth):
                bond, how = None, "chemisorbed (covalent bonds in the structure)"
            elif passivated:
                bond, how = _physisorbed(a, b, na, nb), "dispersion (H-passivated surface)"
            else:
                bond = bonding_for(a, b, na, nb)
                how = "ideal (reactive surface)" if bond is None else "dispersion (MACE+D3 contact)"
        elif passivated:
            bond, how = _dispersion_contact(a, b, na, nb), "dispersion (H-passivated surface)"
        else:
            bond = bonding_for(a, b, na, nb)
            how = "ideal" if bond is None else "MACE contact stiffness"
        both_crystal = a in CRYSTALS and b in CRYSTALS
        epi = both_crystal and not (is_metal(a) or is_metal(b))
        ifs.append(interface(a, b, na, nb, sharp=sharp, bonding=bond, epitaxial=epi))
        contacts.append(f"{a}/{b}: {how}")
    term["contacts"] = contacts
    return L, R, [l[:4] for l in layers], ifs, term


def predict(cif_path, temperatures, context):
    L, R, layers, ifs, term = build(cif_path, context)
    log(f"{context.get('id')}: left {L[2]}; right {R[2]}")
    log("  stack: " + " | ".join(f"{n}{'/' + s if s else ''}{'' if t is None else ' (%.2f nm)' % (t * 1e9)}"
                                for n, s, t, _ in layers) + f"; surfaces: {term}")
    same = len(layers) == 2 and L[0] == R[0] and L[1] == R[1]

    def G_at(T):
        with np.errstate(over="ignore", under="ignore", invalid="ignore", divide="ignore"):
            if same:
                return Side(L[0], L[1]).G_rad(T)
            return network([(n, t) for n, _, t, _ in layers], ifs, T, P)[0]

    def debye(T):
        from model import G_DMM_debye
        return G_DMM_debye(Side(L[0], L[1]), Side(R[0], R[1]), T)

    out = []
    for T in temperatures:
        T = float(T)
        # below T_LOW the frequency grid (0.075 THz bins) no longer resolves the
        # thermal phonons: G(T_LOW) scaled with the Debye-model conductance of the
        # two crystals (T^3 at the lowest temperatures, flatter for soft crystals)
        G = G_at(T) if T >= T_LOW else G_at(T_LOW) * debye(T) / debye(T_LOW)
        if not (np.isfinite(G) and G > 0):
            raise ValueError(f"non-physical conductance {G} at {T} K")
        out.append(float(G / 1e6))
    log("  G(T) = " + ", ".join(f"{T:g} K: {g:.1f}" for T, g in zip(temperatures, out)))
    return out
