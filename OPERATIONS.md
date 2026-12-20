# Command-line operations and debugging guide

[中文](OPERATIONS_CN.md) | [Project guide](README.md) | [CLI parameter reference](CLI_REFERENCE.md)

Commands for data preparation, quantum calculations, training, prediction and maintenance. Replace `<...>` with actual values.

## 1. Environment, paths and files

For the device bridge, performance training and screening from certified data, use Python 3.12, Git LFS, an OpenMP runtime and the Arial font. Start in the parent directory.

```bash
git lfs install
git clone https://github.com/Yang-happylab/Perovskite-Passivator-Screening-Agent.git pool_bo
git -C pool_bo lfs pull
conda create -n BO_env python=3.12 pip -y
conda activate BO_env
python -m pip install -r pool_bo/requirements-screening.txt
python -m pip install --no-deps mordred==1.2.0
python -m pool_bo.scripts.check_paths
```

Install Mordred separately to retain the specified NumPy, NetworkX and six dependencies. See [model provenance](MODEL_PROVENANCE.md) and [scientific dependencies](SCIENTIFIC_DEPENDENCIES.md) for single-molecule inference, generation and external quantum programs.

Keep the package directory named `pool_bo`; setting `PYTHONPATH` is unnecessary. Run the path check after copying the repository to another drive.

The table lists runtime paths, including restored and generated files. Shipped assets are listed in the [release guide](release/README.md).

| Location | Purpose |
| --- | --- |
| `data/inputs/training_data.csv` | Molecular and experimental inputs |
| `data/inputs/device_data.csv` | Device supervision data |
| `data/inputs/posterior_device.csv` | Table for posterior device evaluation |
| `data/state/virtual_library.csv` | Managed virtual candidates |
| `data/state/commercial/` | Commercial molecules and supplier provenance |
| `data/state/fixed/shared_quantum_cache.sqlite` | Read-only fixed-geometry single-point properties |
| `data/state/fixed/repair_certification/` | Certified quantum records and candidate library membership |
| `data/state/fixed/calibration/` | Calibration parameters for the fixed geometries |
| `data/state/fixed/unimol2/target_manifest.json` | Definitions of the 50 scalar targets |
| `data/state/fixed/training/` | MoLlama structure corpus and manifest |
| `data/state/repair_certification/` | Structure certification used to train the MoLlama adapter |
| `data/state/strength_stability/` | Active device-target pointer |
| `data/state/calculation/` | Independent quantum calculations, calibration and certification |
| `data/cache/` | Rebuildable descriptor and embedding caches |
| `outputs/models/` | Models, version manifests and training diagnostics |
| `outputs/predictions/` | Predictions, recommendations and analyses for each run |
| `outputs/quantum/` | DFT, shared xTB, XYZ and sandbox outputs |
| `outputs/logs/` | Runtime logs |
| `release/` | Calibration, molecular and performance models, device bridge and recommendations with a restoration manifest |

Configure external resources for your installation; replace the example paths as needed:

```bash
export MULTIWFN_EXE="$HOME/bin/Multiwfn"
export MULTIWFN_LIB_DIR="$HOME/bin/lib"
export MULTIWFN_SETTINGS="$HOME/bin/settings.ini"
export XTB_ATOM_REFS_DIR="$HOME/.cache/pool_bo"
export POOL_BO_DFT_ROOT="/path/to/dft"
export POOL_BO_ATOM_FCHK_DIR="/path/to/atomfchk"
python -m pool_bo.scripts.check_paths
```

Configure ChemSpider through the `CHEMSPIDER_API_KEY` environment variable or local `config.local.toml`, following `config.local.toml.example`. Package initialization configures the Hugging Face mirror.

## 2. Using the published assets

Screening uses the certified quantum properties and the fitted performance models. Molecular generation and Uni-Mol2 inference require the corresponding base models. See [model provenance](MODEL_PROVENANCE.md) for the file hashes and licensing terms.

After the Git LFS download in section 1, verify the archive hashes in the [training-data guide](data/training/baseline_v1/README.md). Restore the files into a fresh checkout from the directory containing `pool_bo/`.

```bash
tar --keep-old-files -xzf pool_bo/data/training/baseline_v1/training_state.tar.gz -C pool_bo
tar --keep-old-files -xzf pool_bo/data/training/baseline_v1/xyz_structures.tar.gz -C pool_bo
python -m pool_bo.scripts.publish_release --check
python -m pool_bo.scripts.publish_release --restore
python -m pool_bo.scripts.publish_release --restore --execute
python -m pool_bo.scripts.check_model_interfaces --only bo
```

`--check` verifies the 40 files in the [release manifest](release/manifests/release_manifest.json). `--restore` previews the destinations. `--restore --execute` copies the files to unoccupied paths. The final command checks the performance model. In an environment with PyTorch, `python -m pool_bo.scripts.check_model_interfaces` also checks the Uni-Mol2 interface.

### 2.1 Screening from certified identities

The restored model `train_v1` uses the device targets recorded in `data/state/strength_stability/latest_calibrated_targets.json`. Run the following commands to check the inputs and repeat screening with this model. Section 3.6 covers fitting the bridge and training the performance models.

```bash
python -m pool_bo.core.run_pipeline --model-dir outputs/models/predictive/train_v1 --candidate-source certified --preflight-only
python -m pool_bo.core.run_pipeline --model-dir outputs/models/predictive/train_v1 --candidate-source certified
```

The v1 quantum certification supplies `mol_id`, structure, head group, source and `library_membership`. The 19,538 virtual and 4,636 commercial entries comprise 23,688 distinct candidates. Commercial membership takes precedence for shared identities. The `auto` option uses both managed lists when available and otherwise selects an available certification. Use `managed` to select independently prepared lists.

With `POOL_BO_QUANTUM_SOURCE` unset, the workflow automatically selects the database in `data/state/fixed/`. It reads 23,767 certified records for GFN2-xTB single points in ALPB(DMF) and the matching XYZ files in `outputs/quantum/shared/structures/`. The dipole target is the magnitude of the full dipole in Debye at the geometric centre of all atoms. The fixed-geometry database is read-only.

For a separate certified snapshot, set `POOL_BO_QUANTUM_SOURCE=fixed` and point `POOL_BO_FIXED_STATE` to the directory containing its database, calibration, certification and target definitions. Relative paths resolve from the project root. `POOL_BO_DESCRIPTOR_CACHE_DIR` selects a separate descriptor cache.

### 2.2 Alternative measurements

The characterization table has one row per molecule with `ID`, `smiles`, `head`, `PLQY`, `Aged-PLQY`, `Aged-REF` and `XRD_ratio`. The device table contains `Batch`, `ID` and paired `Time` and `Efficiency (%)` columns. Each batch includes REF and at least two times starting at zero. The workflow derives optional gain columns from primary measurements. `input_issues.csv` records unusable measurements, duplicate identities and missing batch references. The standard bridge requires at least six overlapping molecules. `training_exclusions.csv` lists molecules without complete quantum records in the selected source.

After replacing both files in `data/inputs/`, repeat section 3.6. To retain a separate experiment, use the example below. Paths are relative to the project root. The commands create the output directories.

```bash
python -m pool_bo.scripts.build_strength_stability --training-data data/inputs/study.csv --device-data data/inputs/devices.csv --no-activate --output-dir outputs/study/bridge
python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 50 --csv data/inputs/study.csv --target-state outputs/study/bridge/target_state.json --output-dir outputs/study/model
python -m pool_bo.core.run_pipeline --candidate-source certified --model-dir outputs/study/model --csv data/inputs/study.csv --target-state outputs/study/bridge/target_state.json --output-dir outputs/study/predictions
```

## 3. Running the full workflow from source data

For an independent quantum dataset, set `export POOL_BO_QUANTUM_SOURCE=calculation` in the same terminal before starting. The quantum cache, calibration, certification and target definitions reside in `data/state/calculation/`. Calculation files reside in `outputs/quantum/calculation/`. Supply source records, DFT references and the external programs.

The independent workflow proceeds from sources and calibration through structure certification, MoLlama training, generation, R-group transplantation, quantum calculations and recertification. Uni-Mol2 training and device-performance modelling use the corresponding certified data.

To retrain molecular models on the restored package, start in a terminal with `POOL_BO_QUANTUM_SOURCE` unset as in section 2. Run `python -m pool_bo.generation.train_mollama` for the adapter or start at `cache_builder` in section 3.5 for the regression head. The package supplies both certifications and the target manifest. Each model requires its own base weights and training environment.

### 3.1 Sources and commercial library

```bash
python -m pool_bo.generation.download_library --validate-existing
python -m pool_bo.generation.download_library
python -m pool_bo.generation.normalize_commercial_library --dry-run
python -m pool_bo.generation.normalize_commercial_library
python -m pool_bo.generation.commercial_library --molecules "<commercial_molecules.csv>" --catalog "<commercial_catalog_records.csv>" --qc "<commercial_qc.csv>" --execute
python -m pool_bo.generation.experimental_library --execute
```

An ordinary download creates only missing caches; existing caches do not expire with age. The following command refreshes sources over the network and replaces existing files. Use it only when an update is intended:

```bash
python -m pool_bo.generation.download_library --force
```

Normalization reads configured supplier files; `--dry-run` reports paths, whereas the ordinary command writes lists and summaries. Import the normalized molecule, catalog and QC files it produces. Commercial records retain supplier, product and CAS provenance; join them to shared quantum records by `mol_id`.

### 3.2 DFT and calibration

```bash
python -m pool_bo.calibration.dft_library audit
python -m pool_bo.calibration.dft_library prepare --smiles "<counterion-free +1 SMILES>"
python -m pool_bo.calibration.dft_library prepare --smiles "<counterion-free +1 SMILES>" --execute
python -m pool_bo.calibration.calibrate --preflight
```

`prepare --execute` creates identity directories and `identity.json`; supply the DFT job files separately. After preflight passes, choose the operation you need:

| Command | Purpose |
| --- | --- |
| `python -m pool_bo.calibration.calibrate` | Complete required shared xTB records and fit calibration |
| `python -m pool_bo.calibration.calibrate --refit-only` | Refit using existing aligned data |
| `python -m pool_bo.calibration.calibrate --plot-only` | Regenerate diagnostic plots from existing results |
| `python -m pool_bo.calibration.calibrate --force-dft-multiwfn` | Re-extract Multiwfn properties from DFT files |
| `python -m pool_bo.calibration.calibrate --mol-id <mol_id> --preflight` | Check inputs for one specified molecule |
| `python -m pool_bo.calibration.extract_dft` | Rebuild the property index from existing DFT files |

### 3.3 MoLlama and virtual library

```bash
python -m pool_bo.scripts.repair_dataset scan --full
python -m pool_bo.generation.train_mollama
python -m pool_bo.model_release list --model mollama
python -m pool_bo.model_release verify --model mollama --version <version>
python -m pool_bo.generation.generate_library --top-up --version <version>
python -m pool_bo.generation.rgroup_transplant
```

MoLlama uses a separate structure certification. The restored corpus contains 18,968 single-component cations, of which 18,967 yielded SELFIES sequences. Training uses PyTorch, Transformers, Accelerate, PEFT and SELFIES. To expand a virtual library, generate ammonium structures first and transplant each R-group to the other three head types. Top-up stops at the library target.

Resume an unfinished training version:

```bash
python -m pool_bo.generation.train_mollama --version <unfinished_version> --resume
```

Do not reuse a completed version name for another training run or treat `--force` as an ordinary top-up option.

### 3.4 Shared xTB/Multiwfn calculations

```bash
python -m pool_bo.generation.compute_pool_xtb --virtual
python -m pool_bo.generation.compute_pool_xtb --commercial
python -m pool_bo.scripts.repair_dataset scan --full
```

Process the two libraries sequentially, with only one shared-quantum writer active at a time. Ordinary calculation incrementally fills the cache and can continue after interruption.

| Example options | Meaning |
| --- | --- |
| `--virtual --limit 100` | Limit newly calculated or recalculated records; ordinary cache hits do not count |
| `--virtual --retry-failed` | Retry only failed records in the selected library |
| `--commercial --retry-failed` | Retry failed commercial records |
| `--virtual --csv-only` | Update the virtual list without quantum calculations |
| `--virtual --rebuild-library` | Rebuild the list and calculate missing records |
| `--virtual --force` | Recalculate the managed virtual list without clearing the entire shared cache |
| `--virtual --force --rebuild-library` | Rebuild the list and force recalculation |

Check or complete experimental molecules:

```bash
python -m pool_bo.generation.experimental_library --ensure-quantum
python -m pool_bo.generation.experimental_library --ensure-quantum --execute
```

### 3.5 Uni-Mol2

```bash
python -m pool_bo.unimol2_predictor.schema_probe --require-fields --write-target-manifest
python -m pool_bo.unimol2_predictor.cache_builder --cache-dir data/cache/unimol2
python -m pool_bo.unimol2_predictor.multitask_train --dry-run
python -m pool_bo.unimol2_predictor.multitask_train
python -m pool_bo.unimol2_predictor.inference_bundle --preflight --version latest
python -m pool_bo.model_release list --model unimol2
```

The 84M backbone, GPU environment, certified property records and XYZ files are required to rebuild embeddings. For the restored dataset, `cache_builder` reads the 50 target definitions from `data/state/fixed/unimol2/target_manifest.json`. `--dry-run` checks the training inputs. Use `--cache-signature <signature>` to select a cache and `--version <version>` to name a new model. To specify the default training limits explicitly, use the following command in place of the training command above.

```bash
python -m pool_bo.unimol2_predictor.multitask_train --max-epochs 300 --patience 20
```

Training runs for up to 300 epochs and stops after 20 epochs without an improvement in validation loss. The published head uses the checkpoint at zero-based epoch index 182.

### 3.6 Device bridge, final models and recommendations

These commands fit the device bridge, activate its target pointer and train new performance models. The pointer records the SHA-256 hashes of the two experimental input tables. Each model records the hashes of its training table, target pointer and labels. Repeat this sequence after changing either experimental input. Use section 2.2 to keep a separate experiment.

```bash
python -m pool_bo.scripts.build_strength_stability --check-inputs
python -m pool_bo.scripts.build_strength_stability
python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 50
python -m pool_bo.scripts.check_model_interfaces --only bo
python -m pool_bo.core.run_pipeline --model-dir latest --candidate-source certified --preflight-only
python -m pool_bo.core.run_pipeline --model-dir latest --candidate-source certified
```

Strength and Stability_AUC share repeated outer K-fold splits. Each outer training subset determines the descriptor filter, PCA and inner model selection. Both targets use held-out scores to select the model family and dimension. Outer predictions are averaged across repeats for each molecule. The estimates are conditional on the fitted bridge labels.

The component search covers 1 to 20 by default. The upper bound also limits neighboring dimensions in the residual GP committee. The selected predictors retain their fitted dimensions for ranking.

Within each library, exclude high applicability-domain risk and split the remaining molecules by the mean percentile of the two predictive standard deviations and the maximum normalized domain distance. Compute Pareto layers separately using uncertainty-adjusted means for the steady group and means for the exploratory group. Only layers 1 to 3 qualify.

For models trained with this procedure, refit both predictors on each shared outer training subset (50 repeats of five folds by default). Refit the filters, scaling, PCA, regressors and domain estimators. Keep the selected families, dimensions, calibration and residual floors fixed. For predicted Strength S and Stability_AUC A, steady priority is the fraction of refits with S > 0 and A > 1. Exploratory priority is the average of `max(S, 0) * max(A - 1, 0)`. Excessive missingness, high domain risk or a failed numerical check contributes zero to both scores. All refits remain in the denominator.

Sort by decreasing priority within the gate. Resolve ties by layer, hypervolume improvement, group score, risk and molecular ID. Apply structural diversity across both groups in each library, starting with steady candidates. These scores measure sensitivity to resampling conditional on model selection. They do not estimate experimental success probabilities. The raw prediction table contains per-molecule totals and scores. `paired_refits.npz` stores the training masks, candidate identities, valid draws, joint improvements and gain products. `recommendation_selection_summary.json` records the policy and the file checksum.

Each library has a quota of ten untested molecules per group. Run `run_v1` contains 40 untested selections, five additional experimental molecules and 24 reserves. `recommendation_selection_summary.json` records the counts and shortfalls. `candidate_recommendations.csv` and `candidate_recommendation_reserve.csv` list the selections and reserves. The published `commercial_recommendation_sources.csv` links supplier products by `mol_id`. Regenerating these links requires the supplier catalog. With only certified identities, a new screening run writes just the column headers to that file.

### 3.7 Posterior device evaluation

The repository supplies `data/inputs/posterior_device.csv` in wide format with `Batch`, `ID`, `mol_id`, `CAS` and paired Time and PCE columns. The evaluation joins measured samples to saved predictions by `mol_id`. Each batch requires REF measurements and each sample requires eligible predictions for both targets. A table containing only CAS identifiers requires the managed commercial catalog. To evaluate the distributed predictions, run the following command.

```bash
python -m pool_bo.core.posterior_evaluation --run-dir outputs/predictions/run_v1
```

The command uses the saved predicted means and the REF-relative device metrics. Rank 1 is the largest value, and equal values receive midranks. For up to nine samples, the rank plot reports exact two-sided permutation p values. Larger groups use the corresponding SciPy correlation tests. The prediction plot displays the identity line. `prediction_metrics.csv` reports predictive R2, MAE and RMSE directly from paired predictions and measurements.

Install Arial where the command runs. The two PNGs are saved together under `outputs/posterior_evaluation/run_vN/`. Their metadata records the device-file hash, prediction run and model.

## 4. Single-molecule operations and interfaces

Check browser resources or use a custom port:

```bash
python -m pool_bo.gui.browser_workstation --check
python -m pool_bo.gui.browser_workstation --port 8768 --no-open
```

Use the corresponding local URL after changing the port. For a standalone desktop molecule drawing/prediction window, first check Qt and local resources, then launch:

```bash
python -m pool_bo.gui.single_molecule_prediction --check
python -m pool_bo.gui.single_molecule_prediction
```

```bash
python -m pool_bo.gui.browser_workstation
python -m pool_bo.gui.browser_workstation --no-open
python -m pool_bo.unimol2_predictor.fast_prediction --smiles "<salt_smiles>" --strategy robust --timeout-seconds 15
```

Ordinary single-molecule prediction first checks for a complete record in the shared quantum cache. Only cache misses use the AIMNet2/Uni-Mol2 fast path. A CLI invocation includes model cold-start time, so its duration should not be compared directly with a persistent service.

Add `--force-fast` only when testing the fast path explicitly:

```bash
python -m pool_bo.unimol2_predictor.fast_prediction --smiles "<salt_smiles>" --strategy robust --force-fast --timeout-seconds 15
```

For full quantum calculations, use a separate sandbox:

```bash
python -m pool_bo.generation.quantum_sandbox create --sandbox-id user_session
python -m pool_bo.generation.quantum_sandbox plan --sandbox-id user_session --smiles "<salt_smiles>"
python -m pool_bo.generation.quantum_sandbox calculate --sandbox-id user_session --smiles "<salt_smiles>" --execute
python -m pool_bo.generation.quantum_sandbox inspect --sandbox-id user_session
POOL_BO_QUANTUM_SOURCE=calculation python -m pool_bo.generation.quantum_sandbox promote --sandbox-id user_session --smiles "<salt_smiles>"
POOL_BO_QUANTUM_SOURCE=calculation python -m pool_bo.generation.quantum_sandbox promote --sandbox-id user_session --smiles "<salt_smiles>" --execute
```

`plan` and promotion without `--execute` are preflight operations. Promotion stores the new record in `data/state/calculation/` and preserves existing records. Library membership and training eligibility require separate updates.

### 4.1 Conversational calculation

In workstation Settings, choose a provider that serves `gpt-6.2-sol` and enter its API key. For OpenAI, use `https://api.openai.com/v1`. The workstation sets reasoning effort to `max`. The launch environment can specify the same provider with `POOL_BO_AGENT_BASE_URL`, `POOL_BO_AGENT_MODEL` and the corresponding `POOL_BO_AGENT_API_KEY` or `POOL_BO_AGENT_API_KEY_FILE`.

Select one molecule in Molecule drawing, Molecule results or Sandbox, or paste its exact SMILES in chat. For example, send “Run the basic pipeline for C[NH3+] and report the orbital gap and dipole.” A proposal awaiting authorization can be started by replying “yes” in the same conversation. The task uses the molecule shown in the proposal and reports results in that conversation.

Run the basic pipeline in Linux/WSL with xTB, CREST and the user's licensed Gaussian installation. Load the Gaussian environment before starting the workstation so `g16` and `formchk` are available. The calculation uses GFN2-xTB/ALPB(DMF) preoptimization and CREST sampling, then B3LYP-D3(BJ)/def2-SVP optimization and a def2-TZVP single point with SMD(DMF), for one +1 singlet cation. It saves the log, final XYZ, formatted checkpoint and electronic-property CSV under `outputs/quantum/workstation/<task-id>/`. Set `POOL_BO_QUANTUM_THREADS` or `POOL_BO_GAUSSIAN_MEMORY_MB` in the local launch environment to adjust the default of up to four threads and 2048 MB per Gaussian job.

Device-performance screening uses the existing fast prediction and xTB/Multiwfn sandbox routes. An explicit request to review only if both means exceed REF applies the strict thresholds Strength > 0 and REF-relative Stability_AUC > 1. Reports use the results of the selected task. Sharing results with the model and promotion to the formal cache use their respective local controls.

## 5. Repair, caches and result management

### 5.1 Inspect first, then choose the repair scope

The repair workflow operates on a writable calculation dataset and its managed source lists. Select it with `export POOL_BO_QUANTUM_SOURCE=calculation` in a separate terminal.

```bash
python -m pool_bo.scripts.verify_stable_molecule_ids
python -m pool_bo.scripts.verify_shared_quantum_cache
python -m pool_bo.scripts.repair_dataset status
python -m pool_bo.scripts.repair_dataset scan --help
python -m pool_bo.scripts.repair_dataset execute --help
```

Ordinary `scan` maintains the issue registry. `scan --full` publishes or reuses training certification without automatically repairing records. Level 1 re-extracts properties from reusable geometries; Level 2 involves full quantum recalculation and identity reconciliation. Inspect subcommand help to determine the scope, then use the explicit execution options. Do not troubleshoot by applying changes to the entire database at once.

Choose Level 1 or Level 2 for the actual issue; running both is unnecessary:

```bash
python -m pool_bo.scripts.repair_dataset snapshot
python -m pool_bo.scripts.repair_dataset snapshot --execute
python -m pool_bo.scripts.repair_dataset scan
python -m pool_bo.scripts.repair_dataset plan_targets
python -m pool_bo.scripts.repair_dataset status --verbose
python -m pool_bo.scripts.repair_dataset execute --level 1 --limit 1
python -m pool_bo.scripts.repair_dataset execute --level 1 --limit 1 --execute
```

`snapshot` previews a backup; adding `--execute` creates it. `scan` and `plan_targets` update the registry or planning reports. The repair `execute` subcommand still requires the separate `--execute` flag to calculate; `--limit 1` bounds the initial repair. Replace `--level 1` with `--level 2` for full recalculation. Explicitly add `--retry-failed` for deferred failed records.

```bash
python -m pool_bo.scripts.repair_dataset verify
python -m pool_bo.scripts.repair_dataset finalize
python -m pool_bo.scripts.repair_dataset finalize --execute
python -m pool_bo.scripts.repair_dataset scan --full
```

`verify` rechecks issues. `finalize` previews terminal-state handling; `finalize --execute` removes manually excluded records from active lists/caches, so run it only after confirming those exclusions. Finally, recertify the affected training data.

### 5.2 Descriptors and quantum outputs

```bash
python -m pool_bo.scripts.manage_descriptor_cache report
python -m pool_bo.scripts.manage_descriptor_cache cleanup
python -m pool_bo.scripts.manage_descriptor_cache cleanup --execute
python -m pool_bo.scripts.manage_shared_quantum_outputs report
```

Inspect the `cleanup` plan first; `--execute` performs cleanup. Stop training and prediction jobs using the descriptor cache before executing it. Stage orphaned quantum outputs before deleting them:

```bash
python -m pool_bo.scripts.manage_shared_quantum_outputs stage --execute
python -m pool_bo.scripts.manage_shared_quantum_outputs purge --execute
```

`purge` deletes staged backups; confirm that recovery is no longer needed. Training inputs, the shared raw quantum database and model weights are not disposable caches.

### 5.3 Mordred and model contract debugging

The Mordred Calculator has mutable molecule-dependent state and cannot be shared across threads. Batch extraction uses bounded processes and preserves input order. The Mordred v7 cache checks its contract and input fingerprints; supplementary quantum descriptors have a separate contract.

Each target's `final_oof_gate.json` records the OOF checksum, measured scores and selection criteria. Steady HVI for a residual GP uses the OOF residual floor as the reference standard deviation. Candidate uncertainty also includes the applicability-domain penalty.

These descriptor issues do not automatically require rerunning DFT/xTB, calibration, the experimental bridge, MoLlama or Uni-Mol2. Determine the rerun scope from the affected data dependencies.

## 6. Bounded debugging and parameter changes

| Purpose | Command or options |
| --- | --- |
| Check saved models without training | `python -m pool_bo.core.train_model --model-dir latest --preflight-only` |
| Check recommendation inputs only | `python -m pool_bo.core.run_pipeline --model-dir latest --preflight-only` |
| Predict a limited candidate set | `python -m pool_bo.core.run_pipeline --model-dir latest --limit 500` |
| Train a small ensemble | `python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 3 --no-plots` |
| Serial outer-fold reference | Add `--outer-fold-workers 1` during training |
| Select saved models | Use `--model-dir outputs/models/predictive/<version>` |

Small training runs still create models: they are neither read-only checks nor full production-quality validation. Consider outer-fold parallelism together with inner thread budgets; do not simply multiply process counts by unrestricted BLAS threads.

Use the [parameter reference](CLI_REFERENCE.md), the entry point's `--help`, and `config.py` for options. Select PCA dimensionality within training folds; do not tune training parameters using full-pool results.

| Change | Usually requires rerunning |
| --- | --- |
| Device experimental data | Bridge, final models and recommendations |
| Candidate and quantum-record additions | Required calculations and recertification; update affected embeddings/models when training inputs change |
| Mordred calculation or raw cache contract | Descriptors, final models and recommendations |
| Raw quantum algorithm or contract | Relevant calibration and quantum records, certification and affected models |
| Recommendation selection rules only | Predict/select again with compatible models and validate results |
| Interface display only | Interface checks; no model retraining |

## 7. Inspecting results and publishing assets

Run these commands from the directory containing `pool_bo/`. Standalone viewers require PyQt5 or PyQt6; 3D structure comparison also requires QtWebEngine and a graphical desktop under WSL.

### 7.1 Comparing xTB and DFT structures

Open structure comparisons for all registered DFT molecules:

```bash
python -m pool_bo.scripts.dft_xtb_structure_viewer
```

To inspect one or more molecules, supply actual `mol_id` values, separated by commas:

```bash
python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id "<mol_id>"
python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id "<mol_id_1>,<mol_id_2>"
```

The viewer displays DFT and xTB structures in 3D with aligned RMSD, and supports filtering by molecular identifier and RMSD category. To audit structure pairing and write CSV files without opening a window:

```bash
python -m pool_bo.scripts.dft_xtb_structure_viewer --audit-only
python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id "<mol_id>" --audit-only --output-dir outputs/viewers/dft_xtb/manual_check_01
```

Reports default to `outputs/viewers/dft_xtb/run_vN/`; an explicit output directory must not already exist. This operation reads existing structures and writes a pairing audit without running DFT/xTB calculations.

Inputs require registered DFT directories, identity files and matching shared xTB/XYZ structures. The release does not include raw DFT jobs; restoring training XYZ files alone is insufficient for DFT comparison. Missing files and identity mismatches are reported in the audit.

### 7.2 Inspecting recommended molecules

Inspect selected and reserve recommendations from a validated run:

```bash
python -m pool_bo.scripts.recommendation_viewer --run-dir latest
```

Inspect a specified complete run:

```bash
python -m pool_bo.scripts.recommendation_viewer --run-dir "outputs/predictions/<run_version>"
```

`--samples 0` removes the loading limit; `--page-size` controls cards per page. Search by `mol_id`, SMILES or head type. The viewer reads saved results.

The viewer reads the published recommendation run after restoration. Its loader validates the run and selection contracts.

| File | Contents |
| --- | --- |
| `candidate_recommendations.csv` | Final recommended molecules and predictions |
| `candidate_recommendation_reserve.csv` | Reserve recommendations |
| `candidate_predictions_raw.csv` | Predictions for all candidates |
| `commercial_recommendation_sources.csv` | Product, supplier and CAS records joined by `mol_id`. Certified runs without a local catalog use the matching published product records. |
| `paired_refits.npz` | Training subsets, candidate identifiers and paired outcomes |
| `prediction_numeric_guard.json` | Numerical limits and counts of eligible and outlying predictions |
| `recommendation_selection_summary.json` | Selection counts, ranking criteria and paired refit checksum |

### 7.3 Inspecting virtual and commercial libraries

```bash
python -m pool_bo.scripts.virtual_library_viewer --samples 0 --page-size 24
python -m pool_bo.scripts.commercial_library_viewer --samples 0 --page-size 24
```

The viewers read the managed lists by default. Alternatively, select a list that follows the required identity format:

```bash
python -m pool_bo.scripts.virtual_library_viewer --virtual-library data/state/virtual_library.csv
python -m pool_bo.scripts.commercial_library_viewer --commercial-library "<commercial_molecules.csv>"
```

The standalone viewers provide structure cards, search, head filters and pagination for managed lists. Import these lists as described in section 3.1. For the certified candidates supplied with the package, inspect the saved full-pool results in section 7.4.

### 7.4 Browsing results in the browser workstation

Launch the browser workstation as in section 4 and open `http://127.0.0.1:8766/`. Full-pool results and viewers combines the saved prediction landscape, result files and molecular viewers. The selected single-molecule result is highlighted on the landscape; select it to inspect its structure. Use Molecule drawing to enter structures.

Molecular viewers page cards and load each structure when its card becomes visible. Recommendations places selected candidates on the full-pool landscape only when both views refer to the same validated run. Select a colored point to open its structure above the four saved recommendation groups; a run mismatch disables this overlay without changing the cards. Card details retain complete records, DFT/xTB comparisons and repair tags. Experimental molecules reads identities and raw measurements from `training_data.csv`, then checks `device_data.csv` separately by experiment ID for device records; training-table membership alone does not mean device testing is complete.

Results interpretation uses optional diagnostics generated by local training under `diagnostics/06_explainability/` in the model directory. Click a principal component to inspect original features sorted by absolute loading. Signs are retained. The first 15 entries are shown and the rest can be expanded. Loading signs do not indicate performance effects or predictive contributions. Variance-weighted PCA projections describe structural variation. Preview and confirm rankings and definitions before sharing them.

### 7.5 Other diagnostic entry points

Unlike ordinary library viewers, the repair registry viewer can save manual flags. Check the registry and output locations before making changes. Consult help for diagnostic filters:

```bash
python -m pool_bo.scripts.repair_registry_viewer --samples 0 --page-size 24
python -m pool_bo.scripts.repair_registry_viewer --all
python -m pool_bo.scripts.anomaly_report --dry-run
python -m pool_bo.scripts.anomaly_report
python -m pool_bo.scripts.audit_volpol_integrity --workers 1
```

`--all` includes terminal records in the repair registry. The anomaly report's `--dry-run` scans and prints without writing reports; ordinary execution writes reports and repair lists. The VolPol audit reads the shared cache and writes detailed reports/repair lists under `data/integrity/` without modifying raw quantum records. Use `--workers 1` for serial diagnosis.

`scripts/multiwfn_repair.py` is a helper used by the repair workflow, with no standalone CLI. Use `repair_dataset` for repairs.

### 7.6 Publishing validated results

For a local release, prepare an empty `release/` destination and matching model, bridge and screening files. The publisher reads the calibration from `data/state/fixed/calibration/`.

```bash
python -m pool_bo.scripts.publish_release
python -m pool_bo.scripts.publish_release --execute
python -m pool_bo.scripts.publish_release --check
```

The first command previews the selection. `--execute` copies the selected files and writes the manifest. `--check` verifies the files and restoration paths. Keep the manifest and the Git LFS model files together when sharing the release.

## 8. Troubleshooting

| Symptom | Check first |
| --- | --- |
| `pool_bo` cannot be found | Working directory is the package's parent and the folder is still named `pool_bo` |
| xTB/Multiwfn cannot be found | `check_paths` and external-resource environment variables |
| Training certification or XYZ files are missing | Data package restoration and agreement between sources and certification |
| Model contract mismatch | Model version, quantum signature, calibration and descriptor contracts; do not edit version strings to bypass checks |
| OOF gate failure | Saved OOF CSV, actual metrics and inputs; retain failure diagnostics |
| GPU unavailable or insufficient VRAM | CUDA, base model resources, other computation processes and batch settings |
| Failed quantum records are not retried | Explicit `--retry-failed` for the selected library |
| Restore/publication refuses overwrites | Existing destination data; use a fresh copy instead of deleting formal data to bypass the check |
| Results do not appear in the interface | Backend run directory, model/result versions and job status |

Read `outputs/logs/` and the relevant model/run manifests first. Do not clear all of `data/state/` or `outputs/` while troubleshooting.

## 9. Uni-Mol2 full-pool inference and result validation

```bash
python -m pool_bo.unimol2_predictor.fullpool_inference --version unimol2_v1 --state-dir data/state/fixed/unimol2 --chunk-size 500
python -m pool_bo.unimol2_predictor.manifest_validator --state-dir pool_bo/data/state/fixed/unimol2/u3b_r2 --validate-only
```

The first command runs GPU inference and saves chunked results. Runs resume by default; `--no-resume` disables this. The second validates `active_manifest.json` and the chunks. Device-performance prediction and recommendation remain in `core.run_pipeline`.

Inference saves `active_manifest.json` under the state directory's `u3b_r2/` subdirectory. The standalone validator reads a filesystem path, so the example includes `pool_bo/` and that subdirectory. Input geometries, targets and versions must match. Use `--validate-only` when checking saved results.

## 10. Experiment batch comparison

Run from the directory containing `pool_bo/`:

```bash
python -m pool_bo.core.batch_comparison
python -m pool_bo.core.batch_comparison --execute
```

The first command prepares input snapshots and a command manifest. The second runs bridge fitting, training and prediction for both scenarios in a versioned directory. It does not resume or overwrite the prepared directory. The configured training settings and readiness checks apply.

| Scenario | Training rows | Device records |
| --- | --- | --- |
| `batch1` | `batch=1` | `Batch=1`, including its REF records |
| `batch1_2` | `batch` in 1, 2 | `Batch` in 1, 2, including both sets of REF records |

Measurements of first-round molecules taken in device round 2 enter only the cumulative scenario. Device column names are preserved, including repeated measurement headers. `batch` is metadata, not a model feature.

Each comparison under `outputs/batch_comparison/` retains both scenarios' inputs, bridges, models and predictions. `manifest.json` records snapshots, hashes, commands and step status; `comparison.json` summarizes completed results. Failed runs retain completed artifacts.

Each bridge saves a separate `target_state.json` with `--no-activate`. Training and prediction reference it with `--target-state` without updating global targets. For an individual model, use `--csv`, `--target-state` and `--model-dir` to select its matching inputs, targets and model.

OOF scores depend on each scenario's bridge labels and do not measure end-to-end device holdout performance. Label changes and prediction differences for common `mol_id` values are reported separately; eligibility and rankings may differ. This workflow neither trains MoLlama/Uni-Mol2 nor publishes to `release/`.
