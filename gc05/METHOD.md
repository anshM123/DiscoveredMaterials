# METHOD — Grand Challenge 05, entry 2 (Ansh Mishra and Aryan Senthilkumar)

The conductance is computed from the supplied atoms. **No constant is fitted to a conductance, measured or
computed.** The seven fitted constants of our first entry (inelastic law, temperature scale, diffuson weight,
specular efficiencies) are gone, and so is its material library: phonons, contact couplings and their thermal
modulation are computed with MACE-OMAT-0 on each structure's own files. Code: `DiscoveredMaterials/tbc/`
(`structure_model.py`, `structure_phonons.py`).

## 1. Steps for one structure

1. **Crystals** (`left_cif`, `right_cif`). Phonons at the supplied lattice (no relaxation, no name lookup): MACE finite
   displacements, full q-mesh. They give the spectral flux along c, M(ω) = Σ|v_z|δ(ω−ω_q)/2V, the density of states
   D(ω) and the mean-square displacement ⟨u²⟩(T). A solid with more than 150 atoms per cell is treated as a Debye solid
   whose Debye frequency follows from the MACE force constants.
2. **Layers.** Every atom of the interface file is labelled by its bonding environment (neighbour count and
   composition) as left crystal, right crystal or neither. This gives the sequence of layers along c, including
   repeated layers, polymers, metal films, oxides, and intermixed zones. H on a crystal surface ends up in the contact.
3. **Contacts.** At each contact MACE measures the force-constant coupling of the supplied atoms,
   S = Σ|Φ_ij|²/A over pairs (i below, j above): lower atoms get small random-sign displacements and the forces on the
   upper atoms are recorded. The same is done with the atoms at thermal displacements for 300 K and 700 K (random waves of
   a Debye solid with the MACE ⟨u²⟩, continuous across the contact), which gives the modulation S_mod(T) = ⟨|Φ(u) − Φ(0)|²⟩.

## 2. Conductance of a contact

* **Elastic.** Two limits in series at each frequency: the diffuse mismatch flux M₁M₂/(M₁+M₂), and the flux the
  interfacial bonds can carry, Fermi's golden rule (lowest order of the Caroli formula),
  M_g(ω) = (π/2) S g₁g₂/(ω² m₁m₂), with g the density of states per degree of freedom of the outermost atoms: bulk
  value times 2(1−ω²/ω_max²), the exact ratio for the end of a semi-infinite chain. Strong bonds leave the mismatch
  limit; weak (van der Waals) bonds dominate.
* **Inelastic.** The modulated coupling S_mod lets a quantum ω leave one side as ω′ on the other. Its golden-rule
  conductance q competes with the elastic passage g through the same bonds: a share P = q/(q+g+G_lim) of the transfer
  is not frequency-conserving and has the limit G_lim = G₁G₂/(G₁+G₂), G_i the radiation limits. S_mod is
  interpolated in ⟨u²⟩ between the two measured temperatures and cannot exceed S (validity of the expansion). This
  produces the rise above 400 K.
* **Mixed zones.** From the concentration profile: Tamura mass-disorder scattering, and, if the coordination in the zone is
  disordered, the minimum thermal conductivity (Cahill–Watson–Pohl) over its thickness.
* **Electrons.** Metal layers in contact form one block. The electron–phonon step of a metal block (Majumdar–Reddy
  √(g κ_p), g·d for films) is counted only for the share of the contact that is *not* bonded, 1 − √(S/S_metal), with
  S_metal the coupling inside the metal. **This rule is a physical hypothesis, not a derivation:** electrons that share
  bonds with the neighbour couple to its vibrations directly (interfacial electron–phonon coupling, discussed e.g. in
  arXiv:1412.2465 and arXiv:2510.27499).

Layers add in the Landauer way: R = Σ 1/G_contact − Σ 1/G_rad(interior layers), plus t/κ_min for disordered films
beyond 1 nm (the first molecular layer at each contact belongs to the contact). For a repeating file with a small unit
cell coherent with both crystals, the flux of the superlattice's own Bloch phonons (k_∥ conserved) is computed as well
and the larger value is used. A crystal with no interface returns its ballistic conductance. Below 15 K the Debye limit is
used.

## 3. Inputs that are not computed from the files

* MACE-OMAT-0 weights (trained on OMat24, DFT; used as published).
* Literature electron–phonon couplings g and lattice conductivities κ_p of metals, Sommerfeld coefficients and Fermi
  velocities (metal/metal contacts only), cited in `tbc/materials.py`.
* Molecular layers: sound velocities of a glassy polymer (PMMA, 2690 and 1340 m/s) at the layer's own density.
* Numerical choices: probe amplitude 0.02 Å, coupling range 5 Å, three random samples per contact (fixed seeds), layer
  thresholds.

## 4. How the model was chosen (please read)

The equations contain no fitted number, but the *form* of the model was selected while looking at the four public
tests: we tried a spring-type bond factor, bulk instead of surface spectral functions, a Debye–Waller inelastic share,
and a universal electron–phonon resistance, and dropped them. The public tests are therefore not a blind validation.
Entry 1's feedback (47% of Tier A; the request to remove fitted constants) also guided the redesign.

## 5. Results

Public tests (official harness and scorer, inside this image, no network): **4 of 4, eligible.**

| Public test | This model | Threshold |
| --- | --- | --- |
| Al/Si, 100–700 K | +8, +1, 0, 0, −7, −11, −17% | ±20% |
| Al/GaN, 100–700 K | +7, +3, +1, +3, +2, −3, −13% | ±20% |
| 10 nm TiC in Cu/diamond | 1.70 (measured 1.48) | 1.04–1.92 |
| Ti, Ni layers in Au/PMMA/Si | ×1.57, ×1.70 (measured ×1.95, ×2.36) | ≥ ×1.50 |

Interfaces not in the public set, 300 K, on structures we built and relaxed with MACE. The two marked * exposed errors that
we then corrected in the code, so they are checks, not blind tests.

| Interface | Published | This model | Full-dispersion DMM, same phonons |
| --- | --- | --- | --- |
| AlN/GaN(0001) | 490 (wafer), 320 (bonded) | 520 | 547 |
| AlN/4H-SiC(0001) | 470 | 766 | 806 |
| GaN/4H-SiC(0001) | 305 (wafer), 230 (bonded) | 436 | 449 |
| TiN/MgO (001), (111) | ~700, no orientation dependence | 419, 403 | 498, 491 |
| Al on O- vs H-terminated diamond | O higher (×1.6 or more) | 116 vs 9 | 235 vs 235 |
| Al/Si intermixed vs sharp * | lower when mixed | 321 vs 384 | 430 vs 430 |
| GaAs/AlAs, four 1.1 nm periods * | conductivity of W/mK order | 107 (was 37) | – |

On the five absolute values the mean error is 39%, the same as the full-dispersion DMM (38%). The gain over the
DMM is in the response to the interface's structure and in the temperature dependence, not in absolute values
of epitaxial non-metal pairs.

## 6. Limitations

Harmonic crystals plus a perturbative inelastic term; no atomistic wave treatment of single interfaces (diffuse
scattering assumed); epitaxial semiconductor pairs tend to come out high; weakly bound contacts on H-terminated surfaces
low; polymers described by one pair of sound velocities; sampling noise of the modulated coupling about ±15%.

## 7. Running

```bash
python /challenge/harness/run.py --set public
python /challenge/score.py --set public --json /workspace/results/public_score.json
```

Runs without network access. On a GPU a structure needs roughly 20–40 MACE force calls on at most 2,600 atoms plus the
phonons of crystals not seen before; on 4 CPU cores it takes 1–8 minutes.
AI use: code and analysis were developed with Claude (Anthropic) as a coding agent under the authors' direction.
