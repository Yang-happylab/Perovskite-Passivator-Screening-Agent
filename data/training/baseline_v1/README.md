# Certified training data

[中文版](README_CN.md) | [Model assets](../../../release/README.md)

## Fixed-geometry quantum properties

The v1 quantum certification links 23,767 organic cations to their XYZ coordinates and GFN2-xTB single-point properties in ALPB(DMF). Each cation has a formal charge of +1. The dipole target is the magnitude of the full dipole in Debye with the origin at the geometric centre of all atoms. The 50 scalar targets include N-H Wiberg sums and means for 22,440 structures. Both labels are masked for the remaining 1,327 structures.

The state archive restores the SQLite database, quantum certification and target definitions under `data/state/fixed/`. Its quantum signature is `qf_d21c436ec4a8f6e683e656f5`. The XYZ archive restores 23,767 coordinate files to `outputs/quantum/shared/structures/` (43,523,744 uncompressed bytes). Coordinates are in angstroms. The database records the SHA-256 of each XYZ file.

## MoLlama structures

The v1 structure certification is stored in `data/state/repair_certification/`. Of 18,969 eligible structures, 18,968 had a single connected component. The resulting corpus and its manifest are in `data/state/fixed/training/`. SELFIES encoding yielded 18,967 sequences. The training and validation sets contain 17,070 and 1,897 sequences, respectively.

## Restore

The [manifest](manifest.json) records the size and SHA-256 of both archives, each member and the two experimental input tables used in the device bridge. In Linux or WSL, run the following commands from the directory containing `pool_bo/` in a clean checkout.

```bash
(
  set -e
  cd pool_bo/data/training/baseline_v1
  sha256sum -c - <<'SHA256'
0a2c81c6bd3253996d96d531771d647a1d03e9c9f4ab232384937199d0d1a444  training_state.tar.gz
a8e723913f9f206339d85b1bebe540b07201afb2d5e1754bed50b8132950f4ce  xyz_structures.tar.gz
SHA256
  tar --keep-old-files -xzf training_state.tar.gz -C ../../..
  tar --keep-old-files -xzf xyz_structures.tar.gz -C ../../..
)
```

The archive extraction preserves existing files. Restore the [model assets](../../../release/README.md) to install the calibration, trained models and device targets.
