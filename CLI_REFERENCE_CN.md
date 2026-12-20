# 命令行参数参考

[操作手册](OPERATIONS_CN.md) | [项目指南](README_CN.md) | [英文版](CLI_REFERENCE.md)

从 `pool_bo/` 的父目录运行模块。下表列出命令参数；子命令参数及环境相关信息以 `python -m <模块> --help` 为准。

## `pool_bo.calibration.calibrate`

执行 xTB 到 DFT 的校准。

| 选项 | 中文释义 |
|---|---|
| `--plot-only` | 跳过 xTB/DFT 重算，重新读取已缓存的对齐 CSV 与报告，只重新生成 `calibration_plots/`。 |
| `--force-quantum` | 对所选 DFT `mol_id` 集合强制重算共享原始量子记录。 |
| `--force-dft-multiwfn` | 拟合前重新生成 DFT ESP、ADCH 和 VolPol 输出。 |
| `--retry-failed` | 重试所选 DFT `mol_id` 集合在共享缓存中的失败墓碑记录。 |
| `--mol-id MOL_ID` | 要求指定 `mol_id` 存在于完整校准语料中；可重复传入，也可用逗号分隔多个值。 |
| `--refit-only` | 仅从 `xtb_dft_aligned.csv` 重新拟合校准资产，不执行量子计算。 |
| `--preflight` | 只校验 DFT 文件并报告共享缓存覆盖率，不执行计算。 |

## `pool_bo.calibration.dft_library`

管理以 `mol_id` 为键的 DFT 身份目录。每个目录位于 `outputs/quantum/dft/<mol_id>/`，包含 `identity.json`。

| 子命令 | 中文释义 |
|---|---|
| `audit` | 只读审计严格 DFT `mol_id`。 |
| `prepare` | 为指定的 `mol_id` 准备 DFT 目录及 `identity.json`；加 `--execute` 后写入。 |

## `pool_bo.calibration.extract_dft`

提取按 `mol_id` 键控的 DFT 属性和派生三维描述符。

| 选项 | 中文释义 |
|---|---|
| `--dry-run` | 只报告已注册的 DFT 输入和输出路径，不写文件。 |

## `pool_bo.core.batch_comparison`

准备第一批和两批合并的输入快照；加 `--execute` 后在新目录中运行两套流程。训练 `batch` 和器件 `Batch` 按实验时间顺序筛选，保留 REF 行。

| 选项 | 中文释义 |
| --- | --- |
| `--training-data` | 训练 CSV，默认 `data/inputs/training_data.csv`。 |
| `--device-data` | 器件 CSV，默认 `data/inputs/device_data.csv`。 |
| `--device-batch-col` | 器件实验轮次列，默认 `Batch`。 |
| `--output-root` | 版本化运行目录的父目录，默认 `outputs/batch_comparison/`。 |
| `--execute` | 执行两套桥接、训练和预测流程；省略时只准备输入。 |

## `pool_bo.core.posterior_evaluation`

将随仓库提供的后验器件实测与对应选样批次的已保存预测进行比较。

| 选项 | 中文释义 |
| --- | --- |
| `--run-dir RUN_DIR` | 必填。填写全库预测目录的项目相对路径或绝对路径。 |

## `pool_bo.core.run_pipeline`

使用嵌套集成模型进行候选分子预测和推荐。

| 选项 | 中文释义 |
|---|---|
| `--csv CSV` | CSV 数据文件路径。 |
| `--target-state TARGET_STATE` | 与该 CSV 匹配的独立桥接目标清单 `target_state.json`；省略时使用全局清单。 |
| `--output-dir OUTPUT_DIR` | 输出目录。 |
| `--candidate-source {auto,certified,managed}` | 分别为自动选择、认证身份表、独立建库的候选清单。 |
| `--model-dir MODEL_DIR` | 已验证的模型目录或 `latest`；执行预测时必填。 |
| `--preflight-only` | 只校验模型与数据接口，不预测，也不创建输出。 |
| `--limit LIMIT` | 只取前 N 个已缓存且可预测的分子，用于测试。 |
| `--top-n TOP_N` | 每库推荐名额，平均分给稳健型与探索型；默认 `20`，各 10 个。 |

## `pool_bo.core.train_model`

训练自适应 PCA 的 Ridge、LGBM 和 GP 预测模型。

| 选项 | 中文释义 |
|---|---|
| `--csv CSV` | 训练 CSV 路径。默认值：`training_data.csv`。 |
| `--target-state TARGET_STATE` | 与训练 CSV 匹配的独立桥接目标清单 `target_state.json`；省略时使用全局清单。 |
| `--output-dir OUTPUT_DIR` | 输出目录。 |
| `--model-dir MODEL_DIR` | 要评估的契约模型目录，或字面值 `latest`。 |
| `--preflight-only` | 不加载权重或评估数据，只校验已保存模型的接口。 |
| `--nested-ensemble` | 训练自适应 PCA 模型竞争流程。 |
| `--ensemble-size ENSEMBLE_SIZE` | LGBM 委员会成员数。生产默认值：`50`。 |
| `--no-plots` | 禁用诊断图生成，适用于最小冒烟测试。 |
| `--pca-max-components PCA_MAX_COMPONENTS` | PCA 搜索上限，取 1 至 20 的整数，默认 20。残差 GP 集成中相邻维数的子模型同样受该上限约束。 |
| `--pca-selection-repeats PCA_SELECTION_REPEATS` | 用于模型及分量选择的重复交叉验证轮数。 |
| `--validation-seeds VALIDATION_SEEDS` | 固定重复 KFold 种子数。生产默认值：`50`。 |
| `--target-workers TARGET_WORKERS` | 当外层折进程数为 1 时使用的独立目标 worker 数。默认值：`1`。 |
| `--outer-fold-workers OUTER_FOLD_WORKERS` | 严格 OOF 外层折的独立进程数。默认值：`12`；串行参考或调试使用 `1`。 |

## `pool_bo.generation.commercial_library`

导入已规范化的商业分子库。

| 选项 | 中文释义 |
|---|---|
| `--molecules MOLECULES` | 必填；去重后的商业分子 CSV。 |
| `--catalog CATALOG` | 必填；商业产品与来源 CSV。 |
| `--qc QC` | 必填；商业质量控制 CSV。 |
| `--validation VALIDATION` | 可选的来源校验 JSON。 |
| `--execute` | 实际写入受管理的商业分子库。 |

## `pool_bo.generation.compute_pool_xtb`

为虚拟库或商业库分子预计算 xTB 属性。`--virtual` 与 `--commercial` 必须二选一。

| 选项 | 中文释义 |
|---|---|
| `--force` | 强制重算所选列表，但不清空共享缓存，也不重建虚拟库。 |
| `--limit LIMIT` | 最多写入或重算的结果数。默认值：`0`，表示全部；缓存命中不计数。 |
| `--csv-only` | 只重建并写入 `virtual_library.csv` 后退出，不执行 xTB/Multiwfn 计算。 |
| `--rebuild-library` | 重建并以追加协调方式更新 `virtual_library.csv`，不清空共享缓存。 |
| `--retry-failed` | 只重试所选分子中带共享缓存失败墓碑的记录。 |
| `--virtual` | 计算受管理的虚拟候选列表。 |
| `--commercial` | 计算受管理的商业候选列表；不修改 `virtual_library.csv`，与虚拟库共用原始量子缓存。 |

## `pool_bo.generation.download_library`

下载或审计 PubChem、ChemSpider 来源库。

| 选项 | 中文释义 |
|---|---|
| `--pubchem` | 选择 PubChem 来源。 |
| `--chemspider` | 选择 ChemSpider 来源。 |
| `--force` | 手工刷新并替换已有来源缓存。 |
| `--validate-existing` | 只审计已有缓存分子，不访问网络。 |
| `--validate-limit VALIDATE_LIMIT` | 每个来源最多审计的分子数。默认值：`200`；`0` 表示全部。 |
| `--validate-output VALIDATE_OUTPUT` | 审计 CSV 路径。默认值：`data/integrity/library_validation_audit.csv`。 |
| `--validator-audit` | 创建或刷新来源缓存时，在保存前审计各行。 |
| `--validator-filter` | 创建或刷新来源缓存时，应用校验器修复与拒绝规则。 |

## `pool_bo.generation.experimental_library`

构建仅基于来源数据的实验分子 `mol_id` 索引。

| 选项 | 中文释义 |
|---|---|
| `--execute` | 实际写入受管理的索引。 |
| `--ensure-quantum` | 规划共享缓存覆盖；与 `--execute` 同用时计算缓存缺失项。 |
| `--force` | 强制重算所选身份。 |
| `--retry-failed` | 重试所选失败墓碑记录。 |
| `--limit LIMIT` | 最大计算数。默认值：`0`，表示计算全部所选缓存缺失项。 |

## `pool_bo.generation.generate_library`

使用 MoLlama 生成分子。

| 选项 | 中文释义 |
|---|---|
| `--force` | 强制从头重新生成。 |
| `--resume` | 从已有缓存继续。 |
| `--top-up` | 重新校验保留记录，仅生成缺少的配额。 |
| `--version VERSION` | MoLlama 发布版本；省略时使用已核验的 `latest.json` 指针。 |

## `pool_bo.generation.normalize_commercial_library`

把供应商记录规范化为受管理的商业身份表和质量控制表。

| 选项 | 中文释义 |
|---|---|
| `--dry-run` | 只报告配置的输入与输出，不读取数据行，也不写表。 |

## `pool_bo.generation.rgroup_transplant`

从 MoLlama head1 执行 R 基移植。

| 选项 | 中文释义 |
|---|---|
| `--force` | 强制从头重新生成。 |

## `pool_bo.generation.quantum_sandbox`

操作可复用的隔离 xTB/Multiwfn 沙箱，并通过显式步骤提升到正式数据。

| 子命令 | 中文释义 |
|---|---|
| `create` | 创建或重新打开可复用沙箱。 |
| `plan` | 生成只读缓存计划。 |
| `calculate` | 只在沙箱中计算。 |
| `inspect` | 检查沙箱记录和工件。 |
| `promote` | 预检一个结果；加 `--execute` 后写入正式缓存。 |

## `pool_bo.generation.train_mollama`

执行 MoLlama LoRA 训练。

| 选项 | 中文释义 |
|---|---|
| `--resume` | 继续尚未完成的指定版本。 |
| `--epochs EPOCHS` | 训练轮数。`0` 表示使用配置值。 |
| `--version VERSION` | 用于创建或续跑的发布版本名。默认值：`mollama_vN`。 |

## `pool_bo.gui.single_molecule_prediction`

启动单阳离子快速预测的可视化界面。

| 选项 | 中文释义 |
|---|---|
| `--check` | 只检查本地 GUI 前置条件。 |

## `pool_bo.gui.browser_workstation`

启动只监听本机回环地址的浏览器工作站。

| 选项 | 中文释义 |
|---|---|
| `--port PORT` | 回环端口。默认值：`8766`；测试工作区为 `8767`。 |
| `--no-open` | 不自动打开浏览器。 |
| `--check` | 不加载模型或状态，只检查浏览器资源。 |

## `pool_bo.model_release`

检查本地模型发布。

| 子命令 | 中文释义 |
|---|---|
| `list` | 列出本地模型发布。 |
| `resolve` | 解析指定发布。 |
| `verify` | 校验指定发布。 |

## `pool_bo.scripts.anomaly_report`

扫描共享量子缓存，写出异常报告与修复列表。

| 选项 | 中文释义 |
|---|---|
| `--dry-run` | 只扫描并打印发现，不写报告或修复列表。 |

## `pool_bo.scripts.audit_volpol_integrity`

审计 VolPol 参考顺序与共享缓存完整性。对唯一原始量子缓存只读，并在 `data/integrity/` 下写出详细报告和共享缓存修复列表。

| 选项 | 中文释义 |
|---|---|
| `--output-dir OUTPUT_DIR` | 输出目录。 |
| `--workers WORKERS` | 有界进程 worker 数。默认值：`12`；串行一致性参考使用 `1`。 |

## `pool_bo.scripts.build_strength_stability`

构建设备校准的 Strength 与 Stability_AUC 目标。

| 选项 | 中文释义 |
|---|---|
| `--check-inputs` | 只读检查实验表、同批 REF 与有效配对数。 |
| `--training-data TRAINING_DATA` | 相对于项目根目录的原始表征 CSV/XLSX 路径。 |
| `--no-activate` | 仅写入本次运行的 `target_state.json`，不更新全局目标清单和最新运行指针。 |
| `--device-data DEVICE_DATA` | 相对于项目根目录的宽格式器件 CSV/XLSX 路径。 |
| `--batch-col BATCH_COL` | 可选批次列；省略时自动识别 `Batch`、`batch` 或 `batch_id`。 |
| `--stability-definition {self_retention,vs_ref}` | Stability_AUC 定义。默认值：`vs_ref`；另一可选值 `self_retention` 只基于样品自身保持率。 |
| `--bridge-features {I,R,D} [{I,R,D} ...]` | Strength 与 Stability_AUC 共用的映射项，可从 `I`、`R`、`D` 中选择一个或多个。默认值：`I R D`。 |
| `--bootstrap-rounds BOOTSTRAP_ROUNDS` | 用于桥接区间的分子级 bootstrap 轮数。 |
| `--seed SEED` | 随机种子。 |
| `--xrd-epsilon XRD_EPSILON` | XRD epsilon 参数。 |
| `--ridge-lambda RIDGE_LAMBDA` | 标准化平均损失上的固定 L2 lambda。默认值：`0.3`。 |
| `--output-dir OUTPUT_DIR` | 显式输出目录；省略时创建按版本号命名的运行目录。 |

## `pool_bo.scripts.check_model_interfaces`

检查所选量子来源和模型的输入接口。

| 选项 | 中文释义 |
|---|---|
| `--only {all,unimol2,bo}` | 要检查的模型接口，可选 `all`、`unimol2` 或 `bo`。默认值：`all`。 |
| `--unimol2-version UNIMOL2_VERSION` | 指定 Uni-Mol2 发布版本或 `latest`。默认值：`latest`。 |
| `--bo-model-dir BO_MODEL_DIR` | 显式 BO 模型目录或 `latest`。默认值：`latest`。 |

## `pool_bo.scripts.check_paths`

不运行计算，打印可移植的 `pool_bo` 路径解析结果。

## `pool_bo.scripts.commercial_library_viewer`

只读浏览按 `mol_id` 键控的受管理商业分子库。

| 选项 | 中文释义 |
|---|---|
| `--commercial-library COMMERCIAL_LIBRARY` | `commercial_molecules.csv` 路径。 |
| `--samples SAMPLES` | 最多显示的卡片数；`0` 表示全部所选记录。 |
| `--page-size PAGE_SIZE` | 每页渲染的卡片数。 |

## `pool_bo.scripts.dft_xtb_structure_viewer`

比较 xTB 与 DFT 三维结构。

| 选项 | 中文释义 |
|---|---|
| `--mol-id MOL_ID` | 逗号分隔的 `mol_id`；默认选择所有已注册 DFT 结果。 |
| `--audit-only` | 校验 DFT/共享缓存结构对并写 CSV，不打开 Qt。 |
| `--output-dir OUTPUT_DIR` | 查看器报告目录。默认值：`outputs/viewers/dft_xtb/run_vN`。 |

## `pool_bo.scripts.manage_descriptor_cache`

报告或压缩唯一的增量描述符缓存。

| 子命令 | 中文释义 |
|---|---|
| `report` | 报告描述符缓存状态。 |
| `cleanup` | 规划或执行缓存清理与压缩。 |

| 选项 | 中文释义 |
|---|---|
| `--execute` | 删除待清理文件、裁剪过期作用域，并执行 SQLite `VACUUM`。 |

## `pool_bo.scripts.manage_shared_quantum_outputs`

暂存或清除未被 `shared_quantum_cache.sqlite` 引用的共享量子输出。

| 子命令 | 中文释义 |
|---|---|
| `report` | 报告未引用的共享量子输出。 |
| `stage` | 规划或执行暂存移动。 |
| `purge` | 规划或执行清除。 |

| 选项 | 中文释义 |
|---|---|
| `--execute` | 实际执行移动或删除操作。 |

## `pool_bo.scripts.publish_release`

发布已检查的推理与推荐文件，或以不覆盖现有文件的方式恢复。

| 选项 | 中文释义 |
|---|---|
| `--execute` | 实际执行发布或恢复；省略时不执行写入。 |
| `--predictor-dir PREDICTOR_DIR` | 预测器目录。 |
| `--run-dir RUN_DIR` | 运行目录。 |
| `--check` | 在不依赖源工件的情况下校验已有发布；与 `--restore` 互斥。 |
| `--restore` | 不覆盖地恢复；除非同时提供 `--execute`，否则为试运行；与 `--check` 互斥。 |

## `pool_bo.scripts.recommendation_viewer`

只读浏览按 `mol_id` 键控的推荐运行。

| 选项 | 中文释义 |
|---|---|
| `--run-dir RUN_DIR` | 已完成推荐运行的目录、CSV，或 `latest`。 |
| `--samples SAMPLES` | 最多显示的卡片数；`0` 表示全部所选记录。 |
| `--page-size PAGE_SIZE` | 每页渲染的卡片数。 |

## `pool_bo.scripts.repair_dataset`

对共享虚拟库与商业库执行两级修复。各子命令的参数以其 `--help` 为准。

| 子命令 | 中文释义 |
|---|---|
| `snapshot` | 将选定的 CSV/缓存保存为 `*_pre` 回滚文件。 |
| `scan` | 合并确定性审计、异常和手工标签；`--full` 同时发布训练认证。 |
| `plan_targets` | 预计算修复后的身份与重复项主记录。 |
| `status` | 汇总注册表状态与有效操作。 |
| `execute` | 执行一级修复（仅 Multiwfn）或二级修复（完整重算）。 |
| `finalize` | 从活动 CSV/缓存移除手工排除的分子。 |
| `verify` | 重新扫描并报告尚未解决的活动候选。 |

`snapshot`、`execute` 和 `finalize` 须另加 `--execute` 才实际修改数据。

## `pool_bo.scripts.repair_registry_viewer`

查看和编辑按 `mol_id` 键控的修复注册表。

| 选项 | 中文释义 |
|---|---|
| `--registry REGISTRY` | `repair_registry.csv` 路径。 |
| `--tag-output TAG_OUTPUT` | 按 `mol_id` 键控的手工整理 CSV 路径。 |
| `--all` | 除活动修复行外，也显示处于终态的注册表行。 |
| `--samples SAMPLES` | 最多显示的卡片数；`0` 表示全部所选记录。 |
| `--page-size PAGE_SIZE` | 每页渲染的卡片数。 |

## `pool_bo.scripts.verify_shared_quantum_cache`

只读校验 `shared_quantum_cache.sqlite` 的描述符覆盖率。

## `pool_bo.scripts.verify_stable_molecule_ids`

只读校验受管理列表与工件之间的稳定分子 ID。

## `pool_bo.scripts.virtual_library_viewer`

只读浏览按 `mol_id` 键控的虚拟分子库。

| 选项 | 中文释义 |
|---|---|
| `--virtual-library VIRTUAL_LIBRARY` | `virtual_library.csv` 路径。 |
| `--samples SAMPLES` | 最多显示的卡片数；`0` 表示全部所选记录。 |
| `--page-size PAGE_SIZE` | 每页渲染的卡片数。 |

## `pool_bo.unimol2_predictor.cache_builder`

构建 Uni-Mol2 嵌入缓存及其审计清单。

| 选项 | 中文释义 |
|---|---|
| `--cache-dir CACHE_DIR` | 缓存目录。 |
| `--heartbeat-path HEARTBEAT_PATH` | 进度 JSON 路径。默认值：按版本号命名的 Uni-Mol2 审计目录中的 `progress.json`。 |
| `--audit-dir AUDIT_DIR` | `cache_manifest.json` 的审计目录。默认位于 `--heartbeat-path` 旁，或使用按版本号命名的目录。 |
| `--max-molecules MAX_MOLECULES` | 最多处理的分子数。 |
| `--no-progress` | 禁用交互式进度条；周期性进度日志仍会启用。 |

## `pool_bo.unimol2_predictor.fast_prediction`

优先查缓存，对单个盐执行 Strength/Stability 快速预测。

| 选项 | 中文释义 |
|---|---|
| `--smiles SMILES` | 必填；用户提供的盐 SMILES。 |
| `--strategy {balanced,latency,robust}` | 策略，可选 `balanced`、`latency` 或 `robust`。 |
| `--timeout-seconds TIMEOUT_SECONDS` | 超时秒数。 |
| `--predictive-model-dir PREDICTIVE_MODEL_DIR` | 预测模型目录。 |
| `--unimol-version UNIMOL_VERSION` | Uni-Mol 版本。 |
| `--no-session-cache` | 不使用会话缓存。 |
| `--force-fast` | 绕过只读共享缓存查找，用于快速路径诊断。 |

## `pool_bo.unimol2_predictor.fullpool_inference`

对完整候选池执行 Uni-Mol2 推理。

| 选项 | 中文释义 |
|---|---|
| `--run-dir RUN_DIR` | 显式指定推理包运行目录。 |
| `--version VERSION` | Uni-Mol2 发布版本；省略时使用已核验的 `latest.json` 指针。 |
| `--heartbeat-path HEARTBEAT_PATH` | 进度心跳路径。 |
| `--state-dir STATE_DIR` | 状态目录。 |
| `--chunk-size CHUNK_SIZE` | 每个分块的大小。 |
| `--no-resume` | 不从已有状态继续。 |

## `pool_bo.unimol2_predictor.inference_bundle`

辅助发布 Uni-Mol2 推理包。`--register-release RUN_DIR` 与 `--preflight` 必须二选一。

| 选项 | 中文释义 |
|---|---|
| `--register-release RUN_DIR` | 校验已完成的运行，并使其可按版本选择。 |
| `--preflight` | 不加载模型后端，校验选定的发布资产。 |
| `--version VERSION` | `--register-release` 使用的发布版本。默认值：运行目录名。 |

## `pool_bo.unimol2_predictor.manifest_validator`

独立校验 U3b-R3 分块与清单。

| 选项 | 中文释义 |
|---|---|
| `--state-dir STATE_DIR` | 必填；状态目录。 |
| `--run-dir RUN_DIR` | 显式指定推理包运行目录。 |
| `--version VERSION` | Uni-Mol2 发布版本；省略时使用已核验的 `latest.json` 指针。 |
| `--bundle-checksum BUNDLE_CHECKSUM` | 推理包校验和。 |
| `--checkpoint-sha256 CHECKPOINT_SHA256` | 检查点 SHA-256。 |
| `--geometry-signature GEOMETRY_SIGNATURE` | 几何签名。 |
| `--input-signature INPUT_SIGNATURE` | 输入签名。 |
| `--task-id TASK_ID` | 任务 ID。 |
| `--validate-only` | 只执行校验。 |

## `pool_bo.unimol2_predictor.multitask_train`

训练或评估 Uni-Mol2 多任务模型。

| 选项 | 中文释义 |
|---|---|
| `--max-epochs MAX_EPOCHS` | 最大训练轮数。 |
| `--patience PATIENCE` | 早停耐心轮数。 |
| `--batch-size BATCH_SIZE` | 批大小。 |
| `--lr LR` | 学习率。 |
| `--seed SEED` | 随机种子。 |
| `--cache-signature CACHE_SIGNATURE` | `cache_builder` 生成的嵌入缓存目录名；省略时选择与认证绑定的唯一缓存。 |
| `--version VERSION` | 不可变发布版本名。默认值：`unimol2_vN`。 |
| `--heartbeat-path HEARTBEAT_PATH` | 可选的本地进度 JSON 路径。 |
| `--no-progress` | 禁用交互式 epoch 进度条；周期性进度日志仍会启用。 |
| `--dry-run` | 不训练，只检查所选缓存与版本。 |
| `--evaluate-only` | 加载检查点并只执行评估。 |
| `--checkpoint-path CHECKPOINT_PATH` | 仅评估模式所用 `best.pt` 的路径。 |

## `pool_bo.unimol2_predictor.schema_probe`

确定性探测 Uni-Mol2 量子字段架构。

| 选项 | 中文释义 |
|---|---|
| `--cache CACHE` | 共享原始量子 SQLite 路径，可以是项目相对路径或绝对路径。 |
| `--output OUTPUT` | 输出 JSON 报告路径。默认值：Uni-Mol2 版本化审计目录中的 `report.json`。 |
| `--require-fields` | 如果被接受的量子字段数为零，则以非零状态退出。 |
| `--all-fields` | 保留所有数值量子字段，并使用分层标签模式。 |
| `--write-target-manifest` | 按当前量子来源生成 `target_manifest.json`，检查目标名称与数量。 |
| `--min-coverage MIN_COVERAGE` | 每字段的最低覆盖比例。默认值：`0.5`。 |
