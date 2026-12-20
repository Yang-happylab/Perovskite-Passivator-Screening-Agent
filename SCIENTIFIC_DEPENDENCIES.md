# External scientific dependencies

[中文](SCIENTIFIC_DEPENDENCIES_CN.md) | [Project guide](README.md) | [Model provenance](MODEL_PROVENANCE.md) | [Version and hash manifest](scientific_dependencies.json)

These tools are installed separately. The repository does not distribute their executables, Python packages or AIMNet2 weights. Third-party terms apply independently of the project's PolyForm license.

## Roles and verified versions

| Component | Verified version | Role in this workflow |
| --- | --- | --- |
| xTB | 6.7.1, Conda build `h8876d29_4` | GFN2-xTB/ALPB(DMF) screening, optimization, single points, charges and bond orders |
| xTB Python interface | `xtb-python` 22.1, Conda build `py312h66e93f0_2` | Optional environment package. The quantum workflow invokes the `xtb` executable directly. |
| Multiwfn | 2026.6.2, identified from the executable's embedded version banner | Wavefunction analyses including ESP, ALIE, ADCH, orbital-weighted Fukui indices, and atom volume/polarizability |
| AIMNet2 calculator | `aimnet2calc` 0.0.1, commit `dee75c42d30a14989acc212233c9b7c76fb0e764`; ASE 3.28.0 in the inspected environment | Conformer energy screening and preliminary relaxation; final quantum properties are calculated by xTB/Multiwfn |

Versions and hashes describe the environment inspected on 2026-09-12; no molecular calculations were run. This record does not identify the software used for each training datum. Binary hashes are specific to the inspected Linux builds.

## xTB and its Python interface

Both [xTB](https://github.com/grimme-lab/xtb/tree/v6.7.1) and [xtb-python](https://github.com/grimme-lab/xtb-python) use **LGPL-3.0-or-later**, including its commercial-use and redistribution conditions. Obtain them from upstream or Conda-forge; inspected builds and hashes are in the manifest.

## Multiwfn

Multiwfn has [author-defined terms on its official download page](http://sobereva.com/multiwfn/download.html). The terms checked on 2026-09-12 allow academic and commercial use free of charge, redistribution of original or modified code, and distribution as a free component of commercial code. Selling a modified version requires prior consent from the original author, Tian Lu. These terms are not labeled MIT or Apache.

The official terms require citation of both Multiwfn papers below when the program is used or its code incorporated. Cite method papers as applicable.

No license file accompanied the inspected 2026.6.2 executable. The official page stated the terms above when checked on 2026-09-12, but those terms could not be verified against the inspected package. Retain the license and citation files supplied with the executable.

## AIMNet2 code and pretrained model

The [inspected calculator code](https://github.com/isayevlab/AIMNet2/tree/dee75c42d30a14989acc212233c9b7c76fb0e764) has an [MIT license](https://github.com/isayevlab/AIMNet2/blob/dee75c42d30a14989acc212233c9b7c76fb0e764/LICENSE). The project calls `aimnet2calc.aimnet2ase.AIMNet2ASE("aimnet2")`, which selects `aimnet2/aimnet2_wb97m_0.jpt` from the author's [model zoo](https://github.com/zubatyuk/aimnet-model-zoo/tree/aeb1d48c04945376b0a55ccf06546ff98f4f6ac5). The inspected 11,599,829-byte file matches the upstream Git blob; its SHA-256 is in the manifest. It is an upstream pretrained potential.

The [model-zoo snapshot](https://github.com/zubatyuk/aimnet-model-zoo/tree/aeb1d48c04945376b0a55ccf06546ff98f4f6ac5) has no separate license file for the specified `.jpt` weights. Their redistribution terms are unverified; the repository does not distribute them.

The verified workflow uses the calculator commit and model file listed above. When the file is absent, the alias-based loader may download from upstream `main`; verify the resulting file against the manifest.

## Scientific citations

Cite the tools and methods actually used when reporting results:

| Use | Reference |
| --- | --- |
| xTB program and GFN methods | Bannwarth et al., *WIREs Computational Molecular Science*, 11, e1493. [DOI: 10.1002/wcms.1493](https://doi.org/10.1002/wcms.1493) |
| GFN2-xTB | Bannwarth, Ehlert and Grimme, *Journal of Chemical Theory and Computation*, 2019, 15, 1652-1671. [DOI: 10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176) |
| ALPB solvation | Ehlert et al., *Journal of Chemical Theory and Computation*, 2021, 17, 4250-4261. [DOI: 10.1021/acs.jctc.1c00471](https://doi.org/10.1021/acs.jctc.1c00471) |
| Multiwfn, required reference | Lu and Chen, *Multiwfn: A multifunctional wavefunction analyzer*, *Journal of Computational Chemistry*, 2012, 33, 580-592. [DOI: 10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885) |
| Multiwfn, required reference | Lu, *A comprehensive electron wavefunction analysis toolbox for chemists, Multiwfn*, *Journal of Chemical Physics*, 2024, 161, 082503. [DOI: 10.1063/5.0216272](https://doi.org/10.1063/5.0216272) |
| AIMNet2 | Anstine, Zubatyuk and Isayev, *Chemical Science*, 2025, 16, 10228-10244. [DOI: 10.1039/D4SC08572H](https://doi.org/10.1039/D4SC08572H) |

xTB references follow its [official citation list](https://github.com/grimme-lab/xtb/blob/v6.7.1/README.md#citations). Citations do not replace software or model permissions.
