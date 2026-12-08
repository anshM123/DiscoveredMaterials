# METHOD — Grand Challenge 05 (Ansh Mishra and Aryan Senthilkumar)

A frozen, physics-based model of the thermal boundary conductance G(T) built on phonons from a machine-learned
interatomic potential (MACE-OMAT-0). Nothing is fitted per structure or per specimen: one set of global parameters
(Section 5) serves every interface. Full code, data and the validation behind every number:
`/workspace/DiscoveredMaterials` (repository `github.com/anshM123/DiscoveredMaterials`; `tbc/README.md` is the long
technical report).

## 1. Entry point

`/workspace/predict.py` imports `predict(cif_path, temperatures, context)` from
`DiscoveredMaterials/tbc/gc05.py`. For each structure it

1. identifies the two crystals from `left_cif` and `right_cif`,
2. reads the interlayers, surface terminations and interfacial mixing from the interface file,
3. evaluates the stack with the frozen model (`tbc/predict.py: network`, the same code as the command line `tbc.py`).

No name, label or measured value of a structure is used: only the atoms in the three files.

## 2. Physics

**Phonons.** Every crystal is relaxed and its harmonic phonons computed with MACE-OMAT-0 (medium, float64; phonopy
finite displacements, full-zone q-mesh). From them: the spectral flux normal to the interface,
M(ω) = (1/2V) Σ_q,ν |v_⊥| δ(ω − ω_qν), its k∥-resolved version for momentum-conserving channels, the density of
states, sound velocities and mean-square displacements. Polar crystals get LO–TO splitting from literature Born
charges.

**Elastic (harmonic) channel.** Transmission τ(ω) is a mix of a diffuse part (full-dispersion DMM,
τ = M₂/(M₁+M₂)) and a specular part in which channels are matched at equal k∥ (partly coherent interfaces, weight
from the lattice coincidence of the two interface planes times a specular efficiency η). The interfacial bond enters
through a spring factor: a contact stiffness K below the bulk-like stiffness K_ref of the same plane lowers
transmission (stiffness ratios from MACE(+D3) rigid-shift scans).

**Inelastic channel.** Phonons that the elastic channel reflects can be down- or up-converted by interfacial
anharmonic scattering into transmissible modes:
G_L = G_el + P(T)·(G_max − G_el), with P(T) = 1 − exp[−α (T/Θ) exp(−Θ/(bT))] (Slack-type Umklapp rate, Θ the
maximum phonon temperature of the stiffer side) and G_max the conductance reachable with one three-phonon
conversion (radiation limit of the softer side, or of the stiffer side below twice the softer cutoff), times the
bonding factor. Two global constants (α, b); active only for atomically sharp crystal/crystal contacts. This
channel produces the renewed, roughly linear rise of G above ~400 K.

**Measured-temperature convention.** Experiments measure a temperature drop between the two sides' phonon baths.
The Zeng–Chen correction 1/G = 1/G_L − (f/2)(1/G_rad,1 + 1/G_rad,2) is applied with the fraction
f(T) = 1/(1+(T_L/T)^n) (global T_L, n): the substrate is in local equilibrium only where phonon mean free paths
are short compared with the probed region.

**Electrons.** A metal side hands heat from its electrons to its lattice: Majumdar–Reddy conductance √(g κ_p(T))
for a semi-infinite metal, g·d for a thin film, in parallel for all members of a metal block, in series with the
phonon interface. Metal/metal contacts add the electron diffuse-mismatch channel.

**Amorphous solids and polymers.** Debye solids (measured density and sound velocities); SiO₂ and a-Al₂O₃ use
propagons of a MACE melt-quenched glass plus a diffuson weight w. Films add t/κ (glassy films with the Cahill–Pohl
temperature dependence).

**Low temperature.** Below 20 K the frequency grid (0.075 THz bins) does not resolve the thermal phonons; G is
G(20 K) scaled by the Debye-model DMM conductance of the two crystals (MACE sound velocities), which goes as T³
at the lowest temperatures and flattens for soft crystals.

## 3. From the structure files to the model (`tbc/gc05.py`)

* **Crystals.** A crystal file is matched to a library crystal (30 materials: elemental and compound
  semiconductors, nitrides, oxides, carbides, metals) by reduced composition, atomic density (±15%) and the
  lattice period along one of its interface normals (±7% of the file's c). Its cached MACE phonons for that normal
  are used. Any other crystal is computed from the file itself (MACE phonons with normal = c, about a minute on a
  CPU); it inherits element-level constants (e-ph coupling, Born charges) from the library material of the same
  composition or element when there is one.
* **Interlayers** are the atoms of elements that belong to neither crystal, ordered along c:
  H bonded to a crystal surface → passivated surface; C/H/O/N/S/F with carbon → molecular (polymer) layer;
  one metallic element → metal film (thickness from its extent along c plus one atomic layer); other elements →
  inorganic film (library amorphous solid or crystal of that composition).
* **Mixing.** For two crystals in direct contact, atoms on the wrong side of the best dividing plane are counted;
  half a monolayer or more marks the interface as intermixed, which closes the inelastic channel
  (Li et al. 2022 tie the high-temperature rise to atomically sharp interfaces).
* **Bonding.** MACE(+D3) contact stiffness ratios from the bonding cache; reactive metals and hydroxylated oxides
  bond a polymer chemically (ideal contact); noble metals and H-passivated surfaces bind it by dispersion only
  (the computed Au/PMMA stiffness ratio).
* **Conventions** (no growth information is supplied, so they follow the structure):
  * metal/non-metal contacts scatter diffusely; coherent non-metal pairs keep the partly specular channel;
  * a molecular layer's two contact conductances include its first molecular layer on each side (~0.5 nm each),
    so its diffusive bulk resistance counts only max(0, t − 1 nm)/κ;
  * the same crystal on both sides with nothing in between gives that crystal's ballistic (radiation-limit)
    conductance, as the harness defines it;
  * `periodic_along_c` needs no special treatment: in both cases the conductance between the two crystals is
    computed.

## 4. Approximations

Harmonic phonons of bulk crystals (no interfacial modes); transmission from bulk spectra with a spring factor for
the bond (no atomistic Green's function at run time; the repository's AGF tier, `tbc.py --agf`, is the reference
used to calibrate η); one global inelastic law; Debye description of polymers; literature electron–phonon
couplings (Allen's formula, a factor-2 estimate, for metals without a measurement); film conductivities from
literature; interlayer chemistry read from composition only. Expected accuracy (repository validation):
~5–15% for epitaxial Al on Si, GaN, sapphire; ~15–20% for coherent semiconductor pairs against MACE-AGF;
~20–25% for measured semiconductor interfaces; polymer stacks ~10–25%.

## 5. Training data, fitted parameters and validation data

Datasets used, all public:

| Dataset | Use |
| --- | --- |
| OMat24 (DFT, Meta FAIR) | training set of the MACE-OMAT-0 potential (used as published, not retrained) |
| Li et al., Nat. Commun. 13, 4901 (2022), Al/Si specimen 1, G(T) | fit of α, b (inelastic channel) and T_L (n = 8 fixed) |
| Li et al. (2022), Al/native-SiO₂/Si, G(T) | fit of the diffuson weight w = 0.27 |
| 14 MACE-AGF calculations of coherent semiconductor pairs (our own, in the repository) | fit of η = 0.74, η = 0.44 for heterovalent III-V/IV pairs |
| Literature material constants (e-ph coupling g, lattice κ of metals, Sommerfeld γ, λ, Fermi velocities, Born charges, polymer/glass densities and sound velocities, film conductivities), each cited in `tbc/materials.py` | inputs, not fitted |
| Li 2022 Al/GaN, Cheng 2020 Al/sapphire, Sandell 2020, Chang 2019, AGF blind sets | validation only; used as no-regression guards when model variants were accepted or rejected (`tbc/EXPERIMENTS.md`) |

Global parameters (`tbc/params.json`): α = 1.5774, b = 3.8349, T_L = 772.6 K, n = 8, η = 0.74 / 0.44,
w = 0.27. The structure-reading rules of Section 3 were written after reading the public tests and checked
against them; their thresholds (density ±15%, period ±7%, mixing 0.5 monolayer, H bond 1.8 Å, 1 nm molecular
contact) are physical choices, not fits. Nothing was tuned on hidden structures.

## 6. Results on the public tests (`/workspace/results/public_score.json`)

| Public test | This model | Threshold |
| --- | --- | --- |
| Al(111)/Si(111), 100–700 K | −0% to +9% at every temperature | ±20% |
| Al(111)/GaN(0001), 100–700 K | −1% to +15% | ±20% |
| 10 nm TiC in Cu/diamond | ratio 1.42 (measured 1.48) | 1.04–1.92 |
| Ti, Ni adhesion layers in Au/PMMA/Si | ×1.70, ×1.62 (measured ×1.95, ×2.36) | ≥ ×1.50 |

All four pass. Reference methods on the same structures (`score.py --baseline`): AMM 1 of 4, DMM 0 of 4,
full-dispersion DMM 2 of 4, AGF with PET-MAD 0 of 4.

## 7. Reproducing

```bash
python /challenge/harness/run.py --set public
python /challenge/score.py --set public --json /workspace/results/public_score.json
cd /workspace/DiscoveredMaterials/tbc && python tbc.py Al/111 Si/111     # any interface from the command line
python -m pytest -q tests/                                              # unit and regression tests
python make_report.py                                                   # regenerates every reported number
```

Compute: library crystals answer in well under a second per structure; a crystal not in the library costs one
MACE phonon calculation (about a minute on a CPU, seconds on the A100). Everything runs without network access.
AI use: the code and analysis were developed with Claude (Anthropic) as a coding agent under the authors' direction.
