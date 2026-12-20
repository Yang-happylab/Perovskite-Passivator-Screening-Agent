# Command-line parameter reference

[中文版](CLI_REFERENCE_CN.md) | [Operations guide](OPERATIONS.md) | [Project guide](README.md)

Run modules from the directory containing `pool_bo/`. For subcommand arguments, run `python -m <module> <subcommand> --help`.

## `pool_bo.calibration.calibrate`

xTB-to-DFT calibration.

| Option | Function |
| --- | --- |
| `--plot-only` | Regenerate calibration plots from the saved aligned data and report. |
| `--force-quantum` | Recompute shared raw quantum records for selected DFT `mol_id` values. |
| `--force-dft-multiwfn` | Regenerate DFT ESP, ADCH and VolPol outputs before fitting. |
| `--retry-failed` | Retry failed shared-cache records for selected DFT molecules. |
| `--mol-id MOL_ID` | Restrict to registered DFT `mol_id` values; repeat or separate with commas. |
| `--refit-only` | Refit from `xtb_dft_aligned.csv` without quantum calculations. |
| `--preflight` | Check DFT files and shared-cache coverage without calculation. |

## `pool_bo.calibration.dft_library`

Audit or prepare `mol_id`-keyed DFT directories containing `identity.json`.

| Subcommand | Function |
| --- | --- |
| `audit` | Audit registered DFT identities without writes. |
| `prepare` | Prepare one DFT directory and `identity.json`; add `--execute` to write. |

## `pool_bo.calibration.extract_dft`

Extract mol_id-keyed DFT properties and derived 3D descriptors.

| Option | Function |
| --- | --- |
| `--dry-run` | Report registered DFT inputs and output paths without writing files. |

## `pool_bo.core.batch_comparison`

Prepare batch-1 and cumulative batch-1+2 snapshots; `--execute` runs both workflows in a versioned directory. Training `batch` and device `Batch` are filtered chronologically, retaining REF rows.

| Option | Meaning |
| --- | --- |
| `--training-data` | Training CSV; defaults to `data/inputs/training_data.csv`. |
| `--device-data` | Device CSV; defaults to `data/inputs/device_data.csv`. |
| `--device-batch-col` | Device experiment-round column; defaults to `Batch`. |
| `--output-root` | Parent for versioned runs; defaults to `outputs/batch_comparison/`. |
| `--execute` | Execute both bridge, training and prediction workflows; otherwise prepare only. |

## `pool_bo.core.posterior_evaluation`

Compare the bundled posterior device measurements with the saved predictions for the selected cohort.

| Option | Function |
| --- | --- |
| `--run-dir RUN_DIR` | Required full-pool prediction directory, relative to the project root or absolute. |

## `pool_bo.core.run_pipeline`

Predict candidates and select recommendations using a saved ensemble.

| Option | Function |
| --- | --- |
| `--csv CSV` | Path to CSV data file |
| `--target-state TARGET_STATE` | Explicit bridge target_state.json matching --csv |
| `--output-dir OUTPUT_DIR` | Output directory |
| `--candidate-source {auto,certified,managed}` | Choose automatically, read certified membership or use managed library tables. |
| `--model-dir MODEL_DIR` | Validated model directory or `latest`; required for execution. |
| `--preflight-only` | Validate the model/data interface without prediction or output creation |
| `--limit LIMIT` | Limit prediction-ready cached molecules to first N (for testing) |
| `--top-n TOP_N` | Per-library quota; default 20, split evenly between steady and exploratory groups. |

## `pool_bo.core.train_model`

Train adaptive-PCA Ridge, LightGBM and GP predictive models.

| Option | Function |
| --- | --- |
| `--csv CSV` | Training CSV; defaults to `data/inputs/training_data.csv`. |
| `--target-state TARGET_STATE` | Explicit bridge target_state.json for this training dataset |
| `--output-dir OUTPUT_DIR` | Output directory |
| `--model-dir MODEL_DIR` | Inspect a saved model directory or `latest`. |
| `--preflight-only` | Validate a saved model interface without loading weights or evaluation data |
| `--nested-ensemble` | Train the adaptive-PCA model competition. |
| `--ensemble-size ENSEMBLE_SIZE` | LGBM committee members (production default: 50) |
| `--no-plots` | Skip diagnostic plots. |
| `--pca-max-components PCA_MAX_COMPONENTS` | Integer from 1 to 20, default 20. The cap also applies to adjacent dimensions in residual GP committees. |
| `--pca-selection-repeats PCA_SELECTION_REPEATS` | Repeated-CV repeats used for model/component selection |
| `--validation-seeds VALIDATION_SEEDS` | Number of fixed repeated-KFold seeds (production default: 50) |
| `--target-workers TARGET_WORKERS` | Independent target workers when outer-fold workers = 1; default 1. |
| `--outer-fold-workers OUTER_FOLD_WORKERS` | Strict-OOF outer-fold processes; default 12, use 1 for serial diagnosis. |

## `pool_bo.generation.commercial_library`

Import a normalized commercial molecule library

| Option | Function |
| --- | --- |
| `--molecules MOLECULES` | Deduplicated commercial molecule CSV |
| `--catalog CATALOG` | Commercial product/provenance CSV |
| `--qc QC` | Commercial QC CSV |
| `--validation VALIDATION` | Optional source validation JSON |
| `--execute` | Write the managed commercial library |

## `pool_bo.generation.compute_pool_xtb`

Pre-compute xTB properties for virtual or commercial library molecules

| Option | Function |
| --- | --- |
| `--force` | Re-compute the selected list without clearing the shared cache or rebuilding the virtual library |
| `--limit LIMIT` | Maximum results to add or recompute (0 = all; cache hits do not count) |
| `--csv-only` | Rebuild and write virtual_library.csv only, then exit without xTB/Multiwfn calculation |
| `--rebuild-library` | Rebuild and append-reconcile virtual_library.csv without clearing shared cache |
| `--retry-failed` | Retry only selected molecules with a shared-cache failure tombstone |
| `--virtual` | Compute the managed virtual candidate list |
| `--commercial` | Compute the managed commercial candidate list. This does not modify virtual_library.csv and shares the raw quantum cache with the virtual library. |

## `pool_bo.generation.download_library`

PubChem / ChemSpider download

| Option | Function |
| --- | --- |
| `--pubchem` | Select PubChem. |
| `--chemspider` | Select ChemSpider. |
| `--force` | Manually refresh and replace existing source caches |
| `--validate-existing` | Audit-only: validate existing cached molecules (no network) |
| `--validate-limit VALIDATE_LIMIT` | Max molecules to audit per source (0=all, default 200) |
| `--validate-output VALIDATE_OUTPUT` | Audit CSV path (default: data/integrity/library_validation_audit.csv) |
| `--validator-audit` | When a source cache is created/refreshed, audit rows before saving |
| `--validator-filter` | When a source cache is created/refreshed, apply validator repairs/rejections |

## `pool_bo.generation.experimental_library`

Build the source-only experimental mol_id index

| Option | Function |
| --- | --- |
| `--execute` | Write the managed index |
| `--ensure-quantum` | Plan shared-cache coverage, or calculate cache misses with --execute |
| `--force` | Recompute selected identities |
| `--retry-failed` | Retry selected failed tombstones |
| `--limit LIMIT` | Maximum calculations; 0 means all selected cache misses |

## `pool_bo.generation.generate_library`

MoLlama molecular generation

| Option | Function |
| --- | --- |
| `--force` | Force re-generate from scratch |
| `--resume` | Resume from existing cache |
| `--top-up` | Revalidate retained records and generate only the missing quota |
| `--version VERSION` | MoLlama release version; omission uses the verified `latest.json` pointer. |

## `pool_bo.generation.normalize_commercial_library`

Normalize supplier records into managed commercial identity and QC tables.

| Option | Function |
| --- | --- |
| `--dry-run` | Report configured paths without reading rows or writing tables. |

## `pool_bo.generation.rgroup_transplant`

R-group transplant from MoLlama head1

| Option | Function |
| --- | --- |
| `--force` | Force re-generate from scratch |

## `pool_bo.generation.quantum_sandbox`

Isolated xTB/Multiwfn calculations with explicit promotion to the formal cache.

| Subcommand | Function |
| --- | --- |
| `create` | Create or reopen a sandbox. |
| `plan` | Inspect cache coverage without writing. |
| `calculate` | Calculate within the sandbox. |
| `inspect` | Inspect saved records and artifacts. |
| `promote` | Check or promote one result; `--execute` writes to the formal cache. |

## `pool_bo.generation.train_mollama`

MoLlama LoRA training

| Option | Function |
| --- | --- |
| `--resume` | Continue an unfinished named version |
| `--epochs EPOCHS` | Number of epochs (0=use config) |
| `--version VERSION` | Release version name for creation or resumption (default: mollama_vN) |

## `pool_bo.gui.single_molecule_prediction`

Single-cation drawing and fast-prediction interface.

| Option | Function |
| --- | --- |
| `--check` | Check local GUI prerequisites. |

## `pool_bo.gui.browser_workstation`

Start the local browser workstation; never exposes a public listener.

| Option | Function |
| --- | --- |
| `--port PORT` | Loopback port (default: 8766; test workspace: 8767) |
| `--no-open` | Do not open a browser automatically |
| `--check` | Check browser assets without loading models or state |

## `pool_bo.model_release`

Inspect local model releases.

| Subcommand | Function |
| --- | --- |
| `list` | List releases. |
| `resolve` | Resolve a selected version. |
| `verify` | Verify release files and metadata. |

## `pool_bo.scripts.anomaly_report`

Scan the shared quantum cache and write an anomaly report plus repair lists.

| Option | Function |
| --- | --- |
| `--dry-run` | Scan and print findings without writing reports or repair lists. |

## `pool_bo.scripts.audit_volpol_integrity`

Audit VolPol reference ordering, elemental provenance and shared-cache completeness. The command writes reports and repair lists under `data/integrity/` without changing raw quantum records.

| Option | Function |
| --- | --- |
| `--output-dir OUTPUT_DIR` | Report directory. |
| `--workers WORKERS` | Process count; default 12, use 1 for serial diagnosis. |

## `pool_bo.scripts.build_strength_stability`

Build device-calibrated Strength and Stability_AUC targets.

| Option | Function |
| --- | --- |
| `--check-inputs` | Inspect the measurement tables, batch references and molecule overlap without fitting. |
| `--training-data TRAINING_DATA` | Raw characterization CSV/XLSX path relative to the project root. |
| `--device-data DEVICE_DATA` | Wide device CSV/XLSX path relative to the project root. |
| `--batch-col BATCH_COL` | Optional batch column. Auto-detects Batch/batch/batch_id when omitted. |
| `--stability-definition {self_retention,vs_ref}` | Stability_AUC definition: vs_ref (default) or the sample-only self_retention alternative. |
| `--bridge-features {I,R,D} [{I,R,D} ...]` | Selected mapping terms shared by Strength and Stability_AUC. Default: I R D. |
| `--bootstrap-rounds BOOTSTRAP_ROUNDS` | Molecule-level bootstrap rounds for bridge intervals. |
| `--seed SEED` | Random seed. |
| `--xrd-epsilon XRD_EPSILON` | XRD epsilon parameter. |
| `--ridge-lambda RIDGE_LAMBDA` | Fixed L2 lambda on standardized average loss (default: 0.3). |
| `--output-dir OUTPUT_DIR` | Explicit output directory. Default creates a versioned run directory. |
| `--no-activate` | Save a run-local `target_state.json` without updating global targets or `latest`. |

## `pool_bo.scripts.check_model_interfaces`

Check the model interface for the selected quantum source.

| Option | Function |
| --- | --- |
| `--only {all,unimol2,bo}` | Model interface to inspect (default: all) |
| `--unimol2-version UNIMOL2_VERSION` | Named Uni-Mol2 release or latest (default: latest) |
| `--bo-model-dir BO_MODEL_DIR` | Explicit BO model directory or latest (default: latest) |

## `pool_bo.scripts.check_paths`

Report resolved project and external-resource paths without calculation.

## `pool_bo.scripts.commercial_library_viewer`

Read-only managed commercial-library explorer, keyed by mol_id

| Option | Function |
| --- | --- |
| `--commercial-library COMMERCIAL_LIBRARY` | Path to commercial_molecules.csv |
| `--samples SAMPLES` | Maximum cards to show; 0 means all selected records |
| `--page-size PAGE_SIZE` | Cards rendered per page |

## `pool_bo.scripts.dft_xtb_structure_viewer`

Compare xTB and DFT structures in 3D.

| Option | Function |
| --- | --- |
| `--mol-id MOL_ID` | Comma-separated mol_id values (default: all registered DFT results) |
| `--audit-only` | Validate DFT/shared-cache structure pairs and write CSV without opening Qt |
| `--output-dir OUTPUT_DIR` | Versioned viewer report directory (default: outputs/viewers/dft_xtb/run_vN) |

## `pool_bo.scripts.manage_descriptor_cache`

Inspect or compact the incremental descriptor cache.

| Subcommand | Function |
| --- | --- |
| `report` | Report cache status. |
| `cleanup` | Preview or execute file cleanup, scope pruning and SQLite compaction. |

| Option | Function |
| --- | --- |
| `--execute` | Apply selected file cleanup, scope pruning, and SQLite VACUUM |

## `pool_bo.scripts.manage_shared_quantum_outputs`

Manage quantum outputs absent from `shared_quantum_cache.sqlite`.

| Subcommand | Function |
| --- | --- |
| `report` | List unreferenced outputs. |
| `stage` | Preview or move unreferenced outputs to backup storage. |
| `purge` | Preview or delete staged backups. |

| Option | Function |
| --- | --- |
| `--execute` | Apply move or delete operations |

## `pool_bo.scripts.publish_release`

Publish checked inference/recommendation files; restore without overwriting.

| Option | Function |
| --- | --- |
| `--execute` | Apply publication or restoration; otherwise preview. |
| `--predictor-dir PREDICTOR_DIR` | Predictive model directory; default `latest`. |
| `--run-dir RUN_DIR` | Recommendation run directory. |
| `--check` | Verify existing release without source artifacts |
| `--restore` | Restore without overwriting; dry-run unless --execute |

## `pool_bo.scripts.recommendation_viewer`

Read-only recommendation-run explorer, keyed by mol_id

| Option | Function |
| --- | --- |
| `--run-dir RUN_DIR` | Completed recommendation run directory, CSV, or 'latest' |
| `--samples SAMPLES` | Maximum cards to show; 0 means all selected records |
| `--page-size PAGE_SIZE` | Cards rendered per page |

## `pool_bo.scripts.repair_dataset`

Two-level repair workflow for the shared molecular pool. Use each subcommand's `--help` to set the repair scope.

| Subcommand | Function |
| --- | --- |
| `snapshot` | Preview or save rollback copies of CSV and cache files. |
| `scan` | Audit records and update the issue registry; `--full` also publishes training certification. |
| `plan_targets` | Plan identity repair and duplicate leaders. |
| `status` | Report registry state and effective actions. |
| `execute` | Preview or run level 1 property extraction or level 2 full recalculation. |
| `finalize` | Preview or remove manually excluded molecules from active data. |
| `verify` | Recheck unresolved records. |

`snapshot`, `execute` and `finalize` require their own `--execute` flag to apply changes.

## `pool_bo.scripts.repair_registry_viewer`

Editable repair-registry viewer, keyed by mol_id

| Option | Function |
| --- | --- |
| `--registry REGISTRY` | Path to repair_registry.csv |
| `--tag-output TAG_OUTPUT` | mol_id-keyed manual curation CSV path |
| `--all` | Show terminal registry rows in addition to active repair rows |
| `--samples SAMPLES` | Maximum cards to show; 0 means all selected records |
| `--page-size PAGE_SIZE` | Cards rendered per page |

## `pool_bo.scripts.verify_shared_quantum_cache`

Read-only descriptor-coverage verification for shared_quantum_cache.sqlite.

## `pool_bo.scripts.verify_stable_molecule_ids`

Read-only verification of stable molecule IDs across managed lists and artifacts.

## `pool_bo.scripts.virtual_library_viewer`

Read-only virtual-library explorer, keyed by mol_id

| Option | Function |
| --- | --- |
| `--virtual-library VIRTUAL_LIBRARY` | Path to virtual_library.csv |
| `--samples SAMPLES` | Maximum cards to show; 0 means all selected records |
| `--page-size PAGE_SIZE` | Cards rendered per page |

## `pool_bo.unimol2_predictor.cache_builder`

Build certified Uni-Mol2 embeddings and an audit manifest.

| Option | Function |
| --- | --- |
| `--cache-dir CACHE_DIR` | Embedding-cache directory. |
| `--heartbeat-path HEARTBEAT_PATH` | Progress JSON path. Default: progress.json in a versioned Uni-Mol2 audit directory. |
| `--audit-dir AUDIT_DIR` | Audit directory for cache_manifest.json. Defaults beside --heartbeat-path or to a versioned directory. |
| `--max-molecules MAX_MOLECULES` | Limit molecules processed. |
| `--no-progress` | Disable the interactive progress bar; periodic progress logs remain enabled. |

## `pool_bo.unimol2_predictor.fast_prediction`

Cache-first single-salt Strength/Stability prediction

| Option | Function |
| --- | --- |
| `--smiles SMILES` | User-supplied salt SMILES |
| `--strategy {balanced,latency,robust}` | Fast-prediction strategy. |
| `--timeout-seconds TIMEOUT_SECONDS` | Prediction time limit in seconds. |
| `--predictive-model-dir PREDICTIVE_MODEL_DIR` | Saved predictive-model directory. |
| `--unimol-version UNIMOL_VERSION` | Uni-Mol2 release version. |
| `--no-session-cache` | Disable in-process session caching. |
| `--force-fast` | Bypass the read-only shared-cache lookup for a fast-path diagnostic |

## `pool_bo.unimol2_predictor.fullpool_inference`

Predict quantum properties for the full candidate pool.

| Option | Function |
| --- | --- |
| `--run-dir RUN_DIR` | Explicit bundle run directory |
| `--version VERSION` | Uni-Mol2 release version; omission uses the verified `latest.json` pointer. |
| `--heartbeat-path HEARTBEAT_PATH` | Progress JSON path. |
| `--state-dir STATE_DIR` | Inference state directory. |
| `--chunk-size CHUNK_SIZE` | Molecules per saved result chunk. |
| `--no-resume` | Disable resumption from saved chunks. |

## `pool_bo.unimol2_predictor.inference_bundle`

Uni-Mol2 inference-bundle release helper

| Option | Function |
| --- | --- |
| `--register-release RUN_DIR` | Validate a completed run and make it selectable by version |
| `--preflight` | Validate the selected release without loading the model backend |
| `--version VERSION` | Release version for --register-release (default: run directory name) |

## `pool_bo.unimol2_predictor.manifest_validator`

U3b-R3 standalone chunk/manifest validator

| Option | Function |
| --- | --- |
| `--state-dir STATE_DIR` | Inference state directory. |
| `--run-dir RUN_DIR` | Explicit bundle run directory |
| `--version VERSION` | Uni-Mol2 release version; omission uses the verified `latest.json` pointer. |
| `--bundle-checksum BUNDLE_CHECKSUM` | Expected inference-bundle checksum. |
| `--checkpoint-sha256 CHECKPOINT_SHA256` | Expected checkpoint SHA-256. |
| `--geometry-signature GEOMETRY_SIGNATURE` | Expected geometry signature. |
| `--input-signature INPUT_SIGNATURE` | Expected input signature. |
| `--task-id TASK_ID` | Target task identifier. |
| `--validate-only` | Validate existing manifest and chunks without updating them. |

## `pool_bo.unimol2_predictor.multitask_train`

Train or evaluate the Uni-Mol2 multitask model.

| Option | Function |
| --- | --- |
| `--max-epochs MAX_EPOCHS` | Maximum training epochs. |
| `--patience PATIENCE` | Early-stopping patience in epochs. |
| `--batch-size BATCH_SIZE` | Training batch size. |
| `--lr LR` | Learning rate. |
| `--seed SEED` | Random seed. |
| `--cache-signature CACHE_SIGNATURE` | Embedding-cache directory name produced by cache_builder. Omit to select the unique cache bound to the certification. |
| `--version VERSION` | Immutable release version name (default: unimol2_vN) |
| `--heartbeat-path HEARTBEAT_PATH` | Optional local progress JSON path |
| `--no-progress` | Disable the interactive epoch bar; periodic progress logs remain enabled |
| `--dry-run` | Check the selected cache and version without training |
| `--evaluate-only` | Load checkpoint and evaluate only |
| `--checkpoint-path CHECKPOINT_PATH` | Path to best.pt for eval-only |

## `pool_bo.unimol2_predictor.schema_probe`

Uni-Mol2 deterministic quantum schema probe

| Option | Function |
| --- | --- |
| `--cache CACHE` | Shared raw-quantum SQLite path (project-relative or absolute) |
| `--output OUTPUT` | Output JSON report path. Default: report.json in a versioned Uni-Mol2 audit directory. |
| `--require-fields` | Exit non-zero if zero quantum fields are accepted |
| `--all-fields` | Retain all numeric quantum fields with tiered label modes |
| `--write-target-manifest` | Write `target_manifest.json` after checking field names and the target count for the active source. |
| `--min-coverage MIN_COVERAGE` | Minimum per-field coverage fraction (default: 0.5) |
