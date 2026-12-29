# Direct molecular dynamics of clean Pt/diamond and Pb/diamond

Question: does clean Pt/diamond carry much more heat than the model says, through energy-exchanging (anharmonic) transfer?
A stand-in potential (linear in its parameters, `sur2.py`) is fitted to MACE-OMAT-0 forces on the contact, including snapshots of its own
dynamics (`sample.py`, `active2.py`, `fit2.py`), and used for classical dynamics between two thermostats (`nemd3.py`). No measured value enters.
`results.txt` has every completed run of the final potential, `ctrl.py` the comparison of the contact coupling with MACE.
Files not kept here: the snapshot sets of the later training rounds (regenerate with `active2.py`).

G in MW m^-2 K^-1 (from the temperature step; mean and standard error over runs, half with the heat flow reversed):

| contact | dynamics | model, classical statistics | model, quantum | published |
|---|---|---|---|---|
| Pt/diamond 75 K | 56 +- 10 (4 runs) | 56 | 23 | |
| **Pt/diamond 75 K, long** | **37 +- 6** (31 and 43, 2 runs of 300 ps) | 56 | 23 | |
| **Pt/diamond 150 K, long** | **36 +- 4** (32 and 40, 2 runs of 300 ps) | | | |
| Pt/diamond 300 K | 28 +- 6 (4 runs, 2 with a 4 times larger area) | 73 | 64 | 145 |
| **Pt/diamond 300 K, long** | **41 +- 2** (4 runs of 500 ps, `nemd4.py`, 29 Dec 2026) | 73 | 64 | 145 |
| Pb/diamond 300 K | 3 and 18 (2 runs) | 23 | 20 | 30 |

The long runs replace the short ones at 300 K: 35 and 40 with the metal hot, 44 and 45 with the diamond hot. The error is statistical only and leaves out the errors
of the potential listed below. The clean contact in these dynamics conducts less than the model says, not more: no missing vibrational channel shows up, and the published value is not explained.
The dynamics are for the (111) face; the published value belongs to (100) and (110).

Limits: the other runs are short (45-80 ps) and noisy; 9 metal layers and 5 diamond bilayers; force errors of the potential at the contact 13-20%; its thermal modulation of the
coupling is larger than that of MACE (0.11 against 0.06 of the coupling for Pt, 0.30 against 0.09 for Pb); a wall at 0.28 A on the carbon
displacements was touched in up to 0.9% of the steps. The fall from 75 to 300 K in the short runs was noise: the long runs give 37, 36 and 41 at 75, 150 and 300 K, flat within their errors. The short runs' agreement with the model at 75 K was therefore chance too; the long dynamics lie below the model at both temperatures. An earlier potential was unstable at 300 K and gave 59 and 46 at 75 K.
