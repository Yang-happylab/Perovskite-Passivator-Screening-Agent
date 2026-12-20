# Quantum descriptor reference

[中文](README_CN.md)

For runtime versions, upstream licenses and citations, see [scientific dependencies](../SCIENTIFIC_DEPENDENCIES.md).

## Scope and target contract

The Uni-Mol2 regression head predicts 50 scalar properties before DFT calibration. The [training package](../data/training/baseline_v1/README.md) contains 23,767 certified cations and their fixed XYZ geometries.

[inference_bundle.json](../release/models/unimol2/unimol2_v1/inference_bundle.json) defines the target order and model signatures.

- Model contract `unimol2_xtb50_m2_q3_v1`
- Quantum signature `qf_d21c436ec4a8f6e683e656f5`
- Fragment schema `head_tail_fraction_v2`
- Geometry signature `xtb_reference_u1a2_v1`
- Target schema `quantum_v3` and manifest signature `3a59abe1c08d572b05e04689a62d2702`
- The v1 quantum certification

Matching assets include the [regression head](../release/models/unimol2/unimol2_v1/best.pt), [split manifest](../release/models/unimol2/unimol2_v1/split_manifest.json) and [model release record](../release/models/unimol2/releases/unimol2_v1.json). The restored target definitions are in `data/state/fixed/unimol2/target_manifest.json`.

## Fixed-geometry dataset and independent calculations

The distributed xTB labels come from GFN2-xTB single points in ALPB(DMF) for charge `+1` and singlet spin. Each XYZ structure was translated to the geometric centre of all explicit atoms, including hydrogen, with internal coordinates held fixed. Molecular connectivity and atom mapping determined the head and tail assignments. Multiwfn descriptors were matched to 23,707 structures and re-extracted for 60 structures.

For independent calculations, `generation.compute_pool_xtb.calculate_raw_quantum` performs the following steps.

1. Generate three-dimensional conformers with explicit hydrogens and rank them by GFN2-xTB/ALPB(DMF) single-point energy using XYZ coordinates in angstroms.
2. Optimize candidates at charge `+1` with the same method and select the lowest converged energy.
3. Read the optimized energy, frontier orbitals, Mulliken charges and Wiberg bond orders, then evaluate the full dipole at the centred fixed geometry.
4. Generate `molden.input` through a bounded electronic-temperature scan.
5. Run Multiwfn ESP, ALIE, atom-volume and polarizability, ADCH and orbital-weighted Fukui analyses.
6. Apply the explicit-hydrogen head/tail partition and `head_tail_fraction_v2` normalization.
7. Store the properties by molecular identity and quantum signature under `data/state/calculation/`.

The fixed-geometry database `data/state/fixed/shared_quantum_cache.sqlite` is read-only. Its 50 targets comprise 31 Multiwfn and 19 xTB properties.

## Units and conventions

- `Eh` means Hartree.
- `eV` means electronvolt.
- `e` means elementary-charge units.
- `Bohr^2` and `Bohr^3` are atomic-unit area and volume.
- `a.u.` means the atomic unit reported by the producing program.
- Wiberg bond orders, Fukui indices, fractions, and `mwfn_ESP_nu` are dimensionless.
- `D` denotes Debye. The ionic dipole depends on the origin. Both Uni-Mol2 and the performance models use the scalar magnitude at the all-atom geometric centre.

## Uni-Mol2 targets

Numbers follow `inference_bundle.json`. Of the 50 targets, 47 have labels for all 23,767 structures. `mwfn_ALIE_Ibar` has 13,986 finite labels. Each N-H Wiberg target has 22,440. Training masks missing labels for each target separately.

### Multiwfn ADCH charges

ADCH means atomic dipole moment corrected Hirshfeld charge. Atom values are partitioned over the explicit-hydrogen head and tail sets.

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 1 | `mwfn_ADCH_head_max` | e | Largest atomic ADCH charge in the head set. |
| 2 | `mwfn_ADCH_head_sum` | e | Sum of atomic ADCH charges in the head set. |
| 3 | `mwfn_ADCH_tail_min` | e | Smallest atomic ADCH charge in the tail set; zero for an empty tail under the active fragment schema. |
| 4 | `mwfn_ADCH_tail_sum` | e | Sum of atomic ADCH charges in the tail set; zero for an empty tail. |

### Multiwfn ALIE

ALIE is the average local ionization energy evaluated on the molecular surface by Multiwfn.

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 5 | `mwfn_ALIE_Ibar` | eV | Overall average surface ALIE. |
| 6 | `mwfn_ALIE_Is_max` | eV | Maximum surface ALIE. |
| 7 | `mwfn_ALIE_Is_min` | eV | Minimum surface ALIE. |

### Multiwfn orbital-weighted Fukui descriptors

The parser reads Multiwfn's condensed orbital-weighted `f+`, `f-`, `f0` and dual-descriptor values. All are dimensionless. `Dualf` stores the maximum absolute value. Despite `max` in its name, `mwfn_f_minus_head_max` stores the minimum head-set `f-` value.

| No. | Field | Definition |
|---:|---|---|
| 8 | `mwfn_Dualf_head_max` | Maximum absolute dual-descriptor value in the head set. |
| 9 | `mwfn_Dualf_tail_max` | Maximum absolute dual-descriptor value in the tail set; zero for an empty tail. |
| 26 | `mwfn_f_minus_head_max` | Minimum, or most negative, `f-` value in the head set. |
| 27 | `mwfn_f_minus_head_sum` | Sum of `f-` values in the head set. |
| 28 | `mwfn_f_plus_head_max` | Maximum `f+` value in the head set. |
| 29 | `mwfn_f_plus_head_sum` | Sum of `f+` values in the head set. |
| 30 | `mwfn_f_plus_tail_max` | Maximum `f+` value in the tail set; zero for an empty tail. |
| 31 | `mwfn_f_zero_head_max` | Maximum `f0` value in the head set. |

### Multiwfn molecular-surface ESP

These values come from the Multiwfn molecular-surface electrostatic-potential analysis. `sigma2` fields are variances in the units shown.

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 10 | `mwfn_ESP_Pi` | eV | Molecular polarity index reported by Multiwfn. |
| 11 | `mwfn_ESP_Vbar` | kcal/mol | Overall average surface electrostatic potential. |
| 12 | `mwfn_ESP_Vs_max` | kcal/mol | Maximum surface electrostatic potential. |
| 13 | `mwfn_ESP_Vs_min` | kcal/mol | Minimum surface electrostatic potential. |
| 14 | `mwfn_ESP_nu` | dimensionless | Balance-of-charges parameter reported by Multiwfn. |
| 15 | `mwfn_ESP_sigma2_minus` | (kcal/mol)^2 | Variance over the negative-potential surface region. |
| 16 | `mwfn_ESP_sigma2_plus` | (kcal/mol)^2 | Variance over the positive-potential surface region. |
| 17 | `mwfn_ESP_sigma2_tot` | (kcal/mol)^2 | Overall surface-potential variance. |

### Multiwfn atom volume and polarizability

Multiwfn assigns effective atom volumes and atom polarizabilities using element reference files for the elements present in the molecule. The pipeline sums atom values over the head, tail, and full molecule. Fractions are generated by the active fragment normalizer.

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 18 | `mwfn_Pol_head` | a.u. | Sum of atom polarizabilities in the head set. |
| 19 | `mwfn_Pol_head_fraction` | dimensionless | `mwfn_Pol_head / mwfn_Pol_total`, bounded to `[0, 1]`. |
| 20 | `mwfn_Pol_tail` | a.u. | Sum of atom polarizabilities in the tail set; zero for an empty tail. |
| 21 | `mwfn_Pol_total` | a.u. | Sum of atom polarizabilities over the molecule. |
| 22 | `mwfn_Vol_head` | Bohr^3 | Sum of effective atom volumes in the head set. |
| 23 | `mwfn_Vol_head_fraction` | dimensionless | `mwfn_Vol_head / mwfn_Vol_total`, bounded to `[0, 1]`. |
| 24 | `mwfn_Vol_tail` | Bohr^3 | Sum of effective atom volumes in the tail set; zero for an empty tail. |
| 25 | `mwfn_Vol_total` | Bohr^3 | Sum of effective atom volumes over the molecule. |

### xTB Mulliken charges and dipole

For the supported monocations, a complete head/tail partition must sum to +1 e within 0.01 e. Certification checks the order of the atomic charge extrema and flags gross corruption above 100 e in absolute value. A missing optional charge label retains its training mask.

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 32 | `xtb_Charge_head_sum` | e | Sum of xTB Mulliken charges in the head set. |
| 33 | `xtb_Charge_max` | e | Largest atom-level xTB Mulliken charge. |
| 34 | `xtb_Charge_min` | e | Smallest atom-level xTB Mulliken charge. |
| 35 | `xtb_Charge_tail_sum` | e | Sum of xTB Mulliken charges in the tail set; zero for an empty tail. |
| 36 | `xtb_Dipole` | D | Full molecular dipole magnitude including atomic dipoles, read from the fourth value on the final xTB `full` line. |

### xTB energy and frontier orbitals

The parser reads frontier-orbital energies in eV from the final xTB orbital table. Let `H = xtb_HOMO`, `L = xtb_LUMO`, `chi = -(H + L) / 2` and `eta = (L - H) / 2`. The separate xTB gap summary retains more precision than the printed orbital energies.

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 37 | `xtb_Electrophilicity` | eV | `chi^2 / (2 * eta)` for `abs(eta) > 1e-12`. |
| 38 | `xtb_Energy` | Eh | Total GFN2-xTB single-point energy at the fixed geometry. |
| 39 | `xtb_Fermi` | eV | Negative frontier-orbital midpoint, `-(H + L) / 2`, computed from the orbital energies. |
| 40 | `xtb_Gap` | eV | HOMO-LUMO energy gap reported in the final xTB summary. |
| 41 | `xtb_HOMO` | eV | Highest occupied molecular-orbital energy. |
| 42 | `xtb_HOMO_m1` | eV | Energy of the occupied orbital immediately below the HOMO. |
| 43 | `xtb_HOMO_m2` | eV | Energy of the second occupied orbital below the HOMO. |
| 44 | `xtb_LUMO` | eV | Lowest unoccupied molecular-orbital energy. |
| 45 | `xtb_LUMO_p1` | eV | Energy of the unoccupied orbital immediately above the LUMO. |
| 46 | `xtb_LUMO_p2` | eV | Energy of the second unoccupied orbital above the LUMO. |

### xTB Wiberg bond-order summaries

The parser reads the sparse WBO file for the fixed geometry and counts each unordered C-N or N-H pair with Wiberg bond order strictly greater than 0.1. The sum and mean require at least one qualifying pair of the specified type. Missing labels are masked during training. [xTB 6.7.1 WBO output](https://github.com/grimme-lab/xtb/blob/v6.7.1/src/main/property.F90#L227-L232)

| No. | Field | Unit | Definition |
|---:|---|---|---|
| 47 | `xtb_WBO_CN_avg` | dimensionless | Mean of collected C-N Wiberg bond-order values. |
| 48 | `xtb_WBO_CN_sum` | dimensionless | Sum of collected C-N Wiberg bond-order values. |
| 49 | `xtb_WBO_NH_avg` | dimensionless | Mean of collected N-H Wiberg bond-order values. |
| 50 | `xtb_WBO_NH_sum` | dimensionless | Sum of collected N-H Wiberg bond-order values. |

## Head/tail partition contract

The partition is derived on an RDKit molecule with explicit hydrogens. A head SMARTS match supplies the head heavy atoms, and hydrogens directly attached to those atoms are added to the head. Every remaining atom belongs to the tail.

| Stored head ID | Display name | Primary mapping SMARTS |
|---:|---|---|
| 1 | Ammonium | `[NH3+]` |
| 2 | Amidinium | `[NH2+]=CN` |
| 3 | Guanidinium | `NC(=[NH2+])N` |
| 4 | Biguanidinium | `N~C(~N)~N~C(~N)~N` |

Head type 4 has additional SMARTS patterns for supported resonance and charge representations. SMARTS matches define the partition.

An empty tail is a valid topology. Under `head_tail_fraction_v2`:

- additive tail values and applicable tail extrema are set to `0`;
- `mwfn_Vol_head_fraction` and `mwfn_Pol_head_fraction` are `1` when the corresponding totals are finite and nonzero;
- head and total volume or polarizability must agree within the normalizer tolerance; and
- the result records zero tail atoms and `fragment_tail_present = 0`.

## Additional raw and bookkeeping fields

The database also stores fragment metadata and three-dimensional screening descriptors. These fields are separate from the 50 Uni-Mol2 targets.

| Field group | Meaning | Storage or use |
|---|---|---|
| `mwfn_ESP_S_plus`, `mwfn_ESP_S_minus` | Positive- and negative-potential surface areas in Bohr^2. | Optional Multiwfn parser outputs for independent calculations. |
| `mwfn_ESP_S_plus_ratio` | `S_plus / (S_plus + S_minus)` when both areas are available and positive. | Optional derived surface descriptor. |
| `fragment_head_atom_count`, `fragment_tail_atom_count`, `fragment_tail_present` | Explicit-hydrogen atom counts and tail presence. | Partition metadata in `props_json`. |
| `SUP_PMI1`, `SUP_PMI2`, `SUP_PMI3` | RDKit principal moments of inertia. | Screening descriptors in `d3d_json`. |
| `SUP_NPR1`, `SUP_NPR2`, `SUP_PMI_ratio12`, `SUP_PMI_ratio13`, `SUP_PMI_ratio23`, `SUP_PMI_spherocity` | Normalized or derived inertia-shape ratios. | Screening descriptors in `d3d_json`. |
| `SUP_MolVolume`, `SUP_Asphericity`, `SUP_Eccentricity`, `SUP_RadiusOfGyration`, `SUP_InertialShapeFactor` | RDKit molecular volume and shape descriptors. | Screening descriptors in `d3d_json`. |
| `SUP_3D_max_pair_dist`, `SUP_3D_donor_acceptor_dist_mean`, `SUP_3D_donor_acceptor_dist_std`, `SUP_3D_donor_acceptor_dist_min`, `SUP_3D_Nplus_Cl_dist` | Maximum interatomic distance, statistics for pairs of N or O atoms and distance between a positively charged N and a Cl atom, in angstroms. | Stored in `d3d_json` when the required atoms are present. |

The `fixed_geometry` object in `molden_metadata_json` records the XYZ SHA-256, quantum signature, Multiwfn provenance and sum of atomic charges. The fixed-geometry property records contain no surface-area or `cal_*` fields. DFT calibration is applied separately for performance modelling.

## Definition sources

- xTB property generation and head/tail mapping: `quantum/xtb_properties.py`
- xTB output and auxiliary-file parsing: `quantum/xtb_parsing.py`
- Multiwfn analyses and parsers: `quantum/multiwfn_descriptors.py`
- Fragment normalization and empty-tail rules: `quantum/fragment_descriptors.py`
- Raw-property integration: `generation/compute_pool_xtb.py`
- Target inclusion and exclusion rules: `unimol2_predictor/target_discovery.py` and `unimol2_predictor/config.py`
- Published target list in [inference_bundle.json](../release/models/unimol2/unimol2_v1/inference_bundle.json)
