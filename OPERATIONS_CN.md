# 命令行操作与调试手册

[English](OPERATIONS.md) | [项目说明](README_CN.md) | [完整参数速查](CLI_REFERENCE_CN.md)

本手册列出数据准备、量子计算、训练、预测和维护命令。将 `<...>` 替换为实际值。

## 1. 环境、路径与文件

从认证数据进行器件桥接、性能训练和候选筛选时，使用 Python 3.12、Git LFS、OpenMP 运行库和 Arial 字体。首次配置可按以下顺序执行。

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

Mordred 使用上列环境中的 NumPy、NetworkX 和 six，单独安装以保持描述符环境一致。单分子推理、生成模型和外部量子计算的运行条件见[模型来源](MODEL_PROVENANCE_CN.md)及[科学依赖](SCIENTIFIC_DEPENDENCIES_CN.md)。

包目录须命名为 `pool_bo`，无需设置 `PYTHONPATH`。复制到其他磁盘后先运行路径检查。

下表列出运行时路径，包括恢复和计算产生的文件。发布资产见[发布说明](release/README_CN.md)。

| 位置 | 用途 |
| --- | --- |
| `data/inputs/training_data.csv` | 分子与实验输入 |
| `data/inputs/device_data.csv` | 器件监督数据 |
| `data/inputs/posterior_device.csv` | 后验器件评估数据表 |
| `data/state/virtual_library.csv` | 虚拟候选清单 |
| `data/state/commercial/` | 商业分子及商品来源 |
| `data/state/fixed/shared_quantum_cache.sqlite` | 只读的固定构象单点性质数据库 |
| `data/state/fixed/repair_certification/` | 量子性质认证及候选库归属 |
| `data/state/fixed/calibration/` | 固定构象校准参数 |
| `data/state/fixed/unimol2/target_manifest.json` | 50 项标量任务的定义 |
| `data/state/fixed/training/` | MoLlama 结构语料及清单 |
| `data/state/repair_certification/` | MoLlama 适配器训练所用的结构认证 |
| `data/state/strength_stability/` | 生效的器件目标指针 |
| `data/state/calculation/` | 独立量子计算、校准和认证记录 |
| `data/cache/` | 可重建的描述符与 embedding 缓存 |
| `outputs/models/` | 模型、版本清单及训练诊断 |
| `outputs/predictions/` | 每次运行的预测、推荐及分析 |
| `outputs/quantum/` | DFT、共享 xTB、XYZ 与沙箱 |
| `outputs/logs/` | 运行日志 |
| `release/` | 校准、分子生成与性能模型、器件桥接和推荐资产及恢复清单 |

可按实际安装位置设置外部资源；不要原样使用示例路径：

```bash
export MULTIWFN_EXE="$HOME/bin/Multiwfn"
export MULTIWFN_LIB_DIR="$HOME/bin/lib"
export MULTIWFN_SETTINGS="$HOME/bin/settings.ini"
export XTB_ATOM_REFS_DIR="$HOME/.cache/pool_bo"
export POOL_BO_DFT_ROOT="/path/to/dft"
export POOL_BO_ATOM_FCHK_DIR="/path/to/atomfchk"
python -m pool_bo.scripts.check_paths
```

ChemSpider 配置使用环境变量 `CHEMSPIDER_API_KEY` 或本地 `config.local.toml`，格式参照 `config.local.toml.example`。Hugging Face 镜像由包初始化设置。

## 2. 使用现有发布资产

候选筛选使用已认证的量子性质和拟合好的性能模型。分子生成和 Uni-Mol2 推理需另行获取对应的基座模型。文件哈希与许可条款见[模型来源](MODEL_PROVENANCE_CN.md)。

按第 1 节下载 Git LFS 文件后，依据[训练数据说明](data/training/baseline_v1/README_CN.md)核验两个归档的哈希。在全新检出的项目中，从包含 `pool_bo/` 的目录执行以下命令。

```bash
tar --keep-old-files -xzf pool_bo/data/training/baseline_v1/training_state.tar.gz -C pool_bo
tar --keep-old-files -xzf pool_bo/data/training/baseline_v1/xyz_structures.tar.gz -C pool_bo
python -m pool_bo.scripts.publish_release --check
python -m pool_bo.scripts.publish_release --restore
python -m pool_bo.scripts.publish_release --restore --execute
python -m pool_bo.scripts.check_model_interfaces --only bo
```

`--check` 验证[发布清单](release/manifests/release_manifest.json)中的 40 个文件。`--restore` 预览恢复路径。`--restore --execute` 将文件复制到尚未占用的目标位置。最后一条命令检查性能模型。安装了 PyTorch 的环境可用 `python -m pool_bo.scripts.check_model_interfaces` 同时检查 Uni-Mol2 接口。

### 2.1 从认证身份表运行

恢复的性能模型 `train_v1` 使用 `data/state/strength_stability/latest_calibrated_targets.json` 记录的器件目标。以下命令检查输入并用该模型重新筛选。重新拟合器件桥接和训练性能模型的步骤见第 3.6 节。

```bash
python -m pool_bo.core.run_pipeline --model-dir outputs/models/predictive/train_v1 --candidate-source certified --preflight-only
python -m pool_bo.core.run_pipeline --model-dir outputs/models/predictive/train_v1 --candidate-source certified
```

v1 量子认证批次 提供 `mol_id`、结构、头基、来源和 `library_membership`。虚拟库有 19,538 条记录，商业库有 4,636 条记录，去重后共 23,688 个候选。两库共有的分子优先归入商业库。`auto` 在两份受管理清单齐备时读取清单，否则选用可用的认证快照。独立建库时可用 `managed` 指定受管理清单。

未设置 `POOL_BO_QUANTUM_SOURCE` 时，程序自动选用 `data/state/fixed/` 下的数据库。程序读取在 ALPB(DMF) 溶剂模型下完成的 23,767 条 GFN2-xTB 固定构象单点记录及 `outputs/quantum/shared/structures/` 中相应的 XYZ 文件。偶极矩取全原子几何中心为原点的总偶极矩模长，单位为 Debye。固定构象数据库以只读方式访问。

如需使用另一套认证快照，设置 `POOL_BO_QUANTUM_SOURCE=fixed`，并将 `POOL_BO_FIXED_STATE` 指向包含其数据库、校准、认证和任务定义的目录。相对路径以项目根目录为基准。可用 `POOL_BO_DESCRIPTOR_CACHE_DIR` 指定独立的描述符缓存目录。

### 2.2 更换实验表

表征表使用 `ID`、`smiles`、`head`、`PLQY`、`Aged-PLQY`、`Aged-REF` 和 `XRD_ratio`。每个分子一行。器件表使用 `Batch`、`ID` 和成对的 `Time`、`Efficiency (%)` 列，每批带 REF，从 0 小时起至少两个时间点。可选增益列从原始表征量推导。缺值、重复身份或缺少同批参考的记录见 `input_issues.csv`。默认桥接至少需要 6 个有效重叠分子。训练所选来源中缺少完整量子记录的分子列在 `training_exclusions.csv`。

替换 `data/inputs/` 中的两张表后重新执行第 3.6 节。若需保留独立实验目录，可沿用以下路径。输入文件相对于项目根目录，输出目录在首次执行时创建。

```bash
python -m pool_bo.scripts.build_strength_stability --training-data data/inputs/study.csv --device-data data/inputs/devices.csv --no-activate --output-dir outputs/study/bridge
python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 50 --csv data/inputs/study.csv --target-state outputs/study/bridge/target_state.json --output-dir outputs/study/model
python -m pool_bo.core.run_pipeline --candidate-source certified --model-dir outputs/study/model --csv data/inputs/study.csv --target-state outputs/study/bridge/target_state.json --output-dir outputs/study/predictions
```

## 3. 从来源数据运行完整流程

从独立量子计算建立数据集时，在同一终端先执行 `export POOL_BO_QUANTUM_SOURCE=calculation`。该流程将量子缓存、校准、训练认证和目标清单写入 `data/state/calculation/`，量子文件写入 `outputs/quantum/calculation/`。需要另备原始来源、DFT 参考和外部程序。

独立建库从来源数据和校准开始，依次进行结构认证、MoLlama 训练、分子生成、R 基团移植、量子计算和再认证。Uni-Mol2 训练和器件性能建模使用相应的认证数据。

若使用第 2 节恢复的固定构象数据重训分子模型，请在未设置 `POOL_BO_QUANTUM_SOURCE` 的终端中运行 `python -m pool_bo.generation.train_mollama` 训练适配器，或从第 3.5 节的 `cache_builder` 开始训练回归头。数据包已提供两套认证和任务清单。两种模型分别需要相应的基座权重和训练环境。

### 3.1 来源与商业库

```bash
python -m pool_bo.generation.download_library --validate-existing
python -m pool_bo.generation.download_library
python -m pool_bo.generation.normalize_commercial_library --dry-run
python -m pool_bo.generation.normalize_commercial_library
python -m pool_bo.generation.commercial_library --molecules "<commercial_molecules.csv>" --catalog "<commercial_catalog_records.csv>" --qc "<commercial_qc.csv>" --execute
python -m pool_bo.generation.experimental_library --execute
```

普通下载仅建立缺失缓存，已有缓存不按时间过期。以下命令会联网刷新并替换已有来源，只在明确需要更新时使用：

```bash
python -m pool_bo.generation.download_library --force
```

规范化读取已配置的供应商文件；`--dry-run` 仅报告路径，普通命令写入清单与摘要。随后导入生成的分子、商品和 QC 文件。商业记录保留供应商、商品和 CAS 来源，以 `mol_id` 关联共享量子记录。

### 3.2 DFT 与校准

```bash
python -m pool_bo.calibration.dft_library audit
python -m pool_bo.calibration.dft_library prepare --smiles "<counterion-free +1 SMILES>"
python -m pool_bo.calibration.dft_library prepare --smiles "<counterion-free +1 SMILES>" --execute
python -m pool_bo.calibration.calibrate --preflight
```

`prepare --execute` 创建身份目录和 `identity.json`，DFT 作业文件需另行放入。预检通过后按目的选择：

| 命令 | 作用 |
| --- | --- |
| `python -m pool_bo.calibration.calibrate` | 补齐所需共享 xTB 记录并拟合校准 |
| `python -m pool_bo.calibration.calibrate --refit-only` | 使用已有对齐数据重新拟合 |
| `python -m pool_bo.calibration.calibrate --plot-only` | 从已有结果重画诊断图 |
| `python -m pool_bo.calibration.calibrate --force-dft-multiwfn` | 从 DFT 文件重新提取 Multiwfn 属性 |
| `python -m pool_bo.calibration.calibrate --mol-id <mol_id> --preflight` | 检查一个明确分子的输入 |
| `python -m pool_bo.calibration.extract_dft` | 从已有 DFT 文件重建属性索引 |

### 3.3 MoLlama 与虚拟库

```bash
python -m pool_bo.scripts.repair_dataset scan --full
python -m pool_bo.generation.train_mollama
python -m pool_bo.model_release list --model mollama
python -m pool_bo.model_release verify --model mollama --version <version>
python -m pool_bo.generation.generate_library --top-up --version <version>
python -m pool_bo.generation.rgroup_transplant
```

MoLlama 使用单独的结构认证。恢复的语料含 18,968 个单组分阳离子，其中 18,967 个通过 SELFIES 编码。训练使用 PyTorch、Transformers、Accelerate、PEFT 和 SELFIES。扩充虚拟库时，先生成铵基结构，再将各 R 基团移植到其他三类头基。达到建库目标后停止增补。

继续未完成的训练版本：

```bash
python -m pool_bo.generation.train_mollama --version <unfinished_version> --resume
```

不要用已完成版本名创建新训练，也不要把 `--force` 当作普通增补。

### 3.4 共享 xTB/Multiwfn 计算

```bash
python -m pool_bo.generation.compute_pool_xtb --virtual
python -m pool_bo.generation.compute_pool_xtb --commercial
python -m pool_bo.scripts.repair_dataset scan --full
```

两个库依次执行，同时只运行一个共享量子写入进程。普通计算增量补齐缓存；中断后可重启继续。

| 选项示例 | 含义 |
| --- | --- |
| `--virtual --limit 100` | 限制新增或重算数量，正常缓存命中不计入 |
| `--virtual --retry-failed` | 只重试所选库的失败记录 |
| `--commercial --retry-failed` | 商业库失败重试 |
| `--virtual --csv-only` | 更新虚拟清单，不运行量子计算 |
| `--virtual --rebuild-library` | 重建清单并补算缺口 |
| `--virtual --force` | 强制重算受管理的虚拟清单；不清空整个共享缓存 |
| `--virtual --force --rebuild-library` | 重建清单并强制重算 |

检查或补齐实验分子：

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

重建嵌入需要 84M 基座、GPU 环境、认证性质记录和 XYZ 文件。使用恢复的数据时，`cache_builder` 从 `data/state/fixed/unimol2/target_manifest.json` 读取 50 项任务定义。`--dry-run` 检查训练输入。可用 `--cache-signature <signature>` 选择缓存，用 `--version <version>` 指定新模型名称。如需显式指定默认训练上限，可用以下命令替换上面的训练命令。

```bash
python -m pool_bo.unimol2_predictor.multitask_train --max-epochs 300 --patience 20
```

最多训练 300 轮，验证损失连续 20 轮未改善时提前停止。发布的回归头使用训练记录中 `epoch=182` 的检查点，轮次从 0 开始编号。

### 3.6 器件桥接、最终模型与推荐

以下命令拟合器件桥接、启用相应的目标指针并训练新的性能模型。指针记录两张实验输入表的 SHA-256。每个模型记录训练表、目标指针和标签文件的 SHA-256。任一实验表变更后，重新执行以下流程。如需保留独立实验，按第 2.2 节操作。

```bash
python -m pool_bo.scripts.build_strength_stability --check-inputs
python -m pool_bo.scripts.build_strength_stability
python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 50
python -m pool_bo.scripts.check_model_interfaces --only bo
python -m pool_bo.core.run_pipeline --model-dir latest --candidate-source certified --preflight-only
python -m pool_bo.core.run_pipeline --model-dir latest --candidate-source certified
```

Strength 和 Stability_AUC 采用相同的外层重复 K 折划分。每个外层训练集独立进行特征筛选、PCA 和内层选模。两项目标均按折外指标选择模型族与维数。每个分子的外层留出预测取跨重复平均值。该评估以已拟合的桥接标签为条件。

主成分数默认在 1 至 20 之间搜索。残差 GP 集成的相邻维数子模型也受上限约束。排序时保持两个目标各自选定的维数。

每个库先排除适用域高风险分子，再对两个预测标准差和最大归一化适用域距离分别计算库内百分位，取三者均值，按相对风险对半分组。稳健型按扣除不确定性后的预测均值计算 Pareto 层，探索型按预测均值计算。各组仅保留第 1 至 3 层。

按该流程训练的模型使用同一套外层训练子集成对重拟合，默认重复 50 次五折划分。每次重新拟合描述符筛选、标准化、PCA、回归和适用域，固定选定的模型族、维数、校准和残差下限。记预测 Strength 为 S，Stability_AUC 为 A。稳健型按 S > 0 且 A > 1 的频率排序。探索型按 `max(S, 0) * max(A - 1, 0)` 的均值排序。特征缺失超限、适用域高风险或数值越界时，两项得分均按零计入，分母保留全部重拟合次数。

入围后按各组得分降序排列，同分时依次比较 Pareto 层、超体积增量、组内综合分、风险和分子标识。每个库先选稳健型，再选探索型，两组共同执行结构多样性约束。得分反映给定选模结果后对重采样的敏感性，不能解释为实验成功概率。原始预测表列出每个分子的计数和得分。`paired_refits.npz` 保存训练子集掩码、候选分子标识及逐次有效性、联合改善和正增益乘积。`recommendation_selection_summary.json` 记录排序规则和文件校验值。

每个库的每组配额为 10 个未测试分子。运行 `run_v1` 入选 40 个未测试分子和 5 个已测试分子，另有 24 个候补。`recommendation_selection_summary.json` 记录实际数量和缺额。入选和候补名单分别见 `candidate_recommendations.csv` 和 `candidate_recommendation_reserve.csv`。发布的 `commercial_recommendation_sources.csv` 按 `mol_id` 关联供应商商品。重新生成这些关联需要供应商目录。仅用认证身份表重新筛选时，该文件只保留列名。

### 3.7 后验器件评估

仓库随附 `data/inputs/posterior_device.csv`，采用器件宽表格式，包含 `Batch`、`ID`、`mol_id`、`CAS` 及配对的时间和 PCE 列。实测样品通过 `mol_id` 与已保存预测配对。每批须包含 REF 实测，每个样品须有两个目标的合格预测。仅提供 CAS 时需准备商业目录。以下命令评估随包提供的预测结果。

```bash
python -m pool_bo.core.posterior_evaluation --run-dir outputs/predictions/run_v1
```

评估使用已保存的预测均值和同批 REF 归一化的器件指标。数值最高者排名第 1，相同数值取平均名次。样品数不超过 9 时，排序图报告双侧精确置换 p 值。更大的样本组采用 SciPy 对应的相关检验。预测图使用等值线。`prediction_metrics.csv` 根据配对预测值和实测值直接计算预测 R2、MAE 和 RMSE。

在运行环境安装 Arial。两张 PNG 一并保存在 `outputs/posterior_evaluation/run_vN/`，图像元数据记录器件文件哈希、预测批次和模型。

## 4. 单分子操作与界面

浏览器资源预检及自定义端口：

```bash
python -m pool_bo.gui.browser_workstation --check
python -m pool_bo.gui.browser_workstation --port 8768 --no-open
```

自定义端口后访问相应的本地 URL。需要独立桌面单分子绘制/预测窗口时，先检查 Qt 和本地资源，再启动：

```bash
python -m pool_bo.gui.single_molecule_prediction --check
python -m pool_bo.gui.single_molecule_prediction
```

```bash
python -m pool_bo.gui.browser_workstation
python -m pool_bo.gui.browser_workstation --no-open
python -m pool_bo.unimol2_predictor.fast_prediction --smiles "<salt_smiles>" --strategy robust --timeout-seconds 15
```

常规单分子命令先查共享量子缓存中的完整记录；未命中才使用 AIMNet2/Uni-Mol2 快速分支。单次 CLI 包含模型冷启动，不应直接与驻留服务耗时比较。

只有调试纯快速分支时添加 `--force-fast`：

```bash
python -m pool_bo.unimol2_predictor.fast_prediction --smiles "<salt_smiles>" --strategy robust --force-fast --timeout-seconds 15
```

需正式量子计算时，使用独立沙箱：

```bash
python -m pool_bo.generation.quantum_sandbox create --sandbox-id user_session
python -m pool_bo.generation.quantum_sandbox plan --sandbox-id user_session --smiles "<salt_smiles>"
python -m pool_bo.generation.quantum_sandbox calculate --sandbox-id user_session --smiles "<salt_smiles>" --execute
python -m pool_bo.generation.quantum_sandbox inspect --sandbox-id user_session
POOL_BO_QUANTUM_SOURCE=calculation python -m pool_bo.generation.quantum_sandbox promote --sandbox-id user_session --smiles "<salt_smiles>"
POOL_BO_QUANTUM_SOURCE=calculation python -m pool_bo.generation.quantum_sandbox promote --sandbox-id user_session --smiles "<salt_smiles>" --execute
```

`plan` 和不带 `--execute` 的提升命令只做预检。提升将新记录保存至 `data/state/calculation/`，保留已有记录。候选库归属和训练资格需另行更新。

### 4.1 对话计算

在工作台“设置”中配置支持 `gpt-6.2-sol` 的服务和相应 API 密钥。OpenAI 的服务地址为 `https://api.openai.com/v1`。工作台为该模型设置 `max` 推理强度。也可在启动环境设置 `POOL_BO_AGENT_BASE_URL`、`POOL_BO_AGENT_MODEL` 以及对应服务的 `POOL_BO_AGENT_API_KEY` 或 `POOL_BO_AGENT_API_KEY_FILE`。

在“分子绘制”“分子结果”或“隔离箱”选中一个分子，也可把其准确的 SMILES 粘贴到对话中。例如“请把 C[NH3+] 按基本流水线算一遍，报告轨道能隙和总偶极矩”。任务若显示等待授权，在同一对话回复“可以”即可执行。计算使用计划中显示的分子，并在原对话中汇报。

在 Linux/WSL 中使用本机的 xTB、CREST 和用户获授权的 Gaussian 安装。启动工作台前加载 Gaussian 环境，使 `g16` 和 `formchk` 可用。基本流水线对一个 +1 单重态阳离子执行 GFN2-xTB/ALPB(DMF) 预优化和 CREST 搜索，再以 B3LYP-D3(BJ)/def2-SVP 优化，并以 def2-TZVP 做单点。Gaussian 两步都采用 SMD(DMF)。日志、最终 XYZ、格式化检查点和电子性质 CSV 保存到 `outputs/quantum/workstation/<任务ID>/`。默认最多使用 4 线程，Gaussian 每作业使用 2048 MB，可在启动环境用 `POOL_BO_QUANTUM_THREADS` 和 `POOL_BO_GAUSSIAN_MEMORY_MB` 调整。

器件性能评估沿用快速预测和 xTB/Multiwfn 隔离箱。明确要求两项均值都优于 REF 才复核时，严格采用 Strength > 0 及相对 REF 的 Stability_AUC > 1。报告引用本次任务结果。向模型分享结果和提升至正式缓存分别通过相应的本地操作完成。

## 5. 修复、缓存与结果管理

### 5.1 先检查，再决定修复范围

修复流程使用可写的独立计算数据集及受管理的来源清单。在单独的终端中执行 `export POOL_BO_QUANTUM_SOURCE=calculation` 选用该数据集。

```bash
python -m pool_bo.scripts.verify_stable_molecule_ids
python -m pool_bo.scripts.verify_shared_quantum_cache
python -m pool_bo.scripts.repair_dataset status
python -m pool_bo.scripts.repair_dataset scan --help
python -m pool_bo.scripts.repair_dataset execute --help
```

普通 `scan` 维护问题登记；`scan --full` 发布或复用训练认证，不自动执行修复。Level 1 面向可复用几何的属性重提取，Level 2 涉及完整量子重算与身份协调。先通过子命令帮助确定范围，再使用其明确的执行选项；不要一次性对整个数据库试错。

具体修复步骤如下，按实际问题选择 Level 1 或 Level 2，不必两种都执行：

```bash
python -m pool_bo.scripts.repair_dataset snapshot
python -m pool_bo.scripts.repair_dataset snapshot --execute
python -m pool_bo.scripts.repair_dataset scan
python -m pool_bo.scripts.repair_dataset plan_targets
python -m pool_bo.scripts.repair_dataset status --verbose
python -m pool_bo.scripts.repair_dataset execute --level 1 --limit 1
python -m pool_bo.scripts.repair_dataset execute --level 1 --limit 1 --execute
```

`snapshot` 预览备份，添加 `--execute` 创建备份；`scan` 和 `plan_targets` 会更新登记或计划报告。修复的 `execute` 子命令仍须另带 `--execute` 才实际计算，`--limit 1` 限制首次修复范围。需要完整重算时将 `--level 1` 改成 `--level 2`；已延期失败项可显式添加 `--retry-failed`。

```bash
python -m pool_bo.scripts.repair_dataset verify
python -m pool_bo.scripts.repair_dataset finalize
python -m pool_bo.scripts.repair_dataset finalize --execute
python -m pool_bo.scripts.repair_dataset scan --full
```

`verify` 重新检查问题；`finalize` 预览终态处理，`finalize --execute` 会从活动清单/缓存移除人工排除记录，仅在确认这些排除后执行。最后重新认证受影响的训练数据。

### 5.2 描述符与量子输出

```bash
python -m pool_bo.scripts.manage_descriptor_cache report
python -m pool_bo.scripts.manage_descriptor_cache cleanup
python -m pool_bo.scripts.manage_descriptor_cache cleanup --execute
python -m pool_bo.scripts.manage_shared_quantum_outputs report
```

`cleanup` 先查看计划，`--execute` 才清理；执行前停止正在使用描述符缓存的训练和预测任务。量子孤儿输出先暂存再删除：

```bash
python -m pool_bo.scripts.manage_shared_quantum_outputs stage --execute
python -m pool_bo.scripts.manage_shared_quantum_outputs purge --execute
```

`purge` 删除已暂存的备份，执行前确认不再需要恢复。训练输入、共享原始量子数据库和模型权重不是可随意清理的缓存。

### 5.3 Mordred 与模型合同调试

Mordred Calculator 存在分子依赖的可变状态，不能跨线程共享。批处理使用有界进程并保持输入顺序。原始 Mordred v7 缓存校验合同和输入指纹；补充量子描述符使用独立合同。

每个目标的 `final_oof_gate.json` 记录 OOF 表的校验值、观测指标及筛选条件。残差 GP 的稳健型 HVI 使用折外残差下限作为参考点的标准差，候选分子另计适用域惩罚。

这类描述符问题不自动要求重算 DFT/xTB、校准、实验桥接、MoLlama 或 Uni-Mol2；应按实际受影响的数据链决定重跑范围。

## 6. 有界调试与参数调整

| 目的 | 命令或参数 |
| --- | --- |
| 检查保存模型，不训练 | `python -m pool_bo.core.train_model --model-dir latest --preflight-only` |
| 只检查推荐输入 | `python -m pool_bo.core.run_pipeline --model-dir latest --preflight-only` |
| 少量候选预测 | `python -m pool_bo.core.run_pipeline --model-dir latest --limit 500` |
| 小规模集成训练 | `python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 3 --no-plots` |
| 串行外层折参考 | 训练时添加 `--outer-fold-workers 1` |
| 指定保存模型 | 使用 `--model-dir outputs/models/predictive/<version>` |

小规模训练仍会创建模型，不是只读检查；也不等同于正式质量验证。正式配置的外层折并行与内层线程预算应一起考虑，不能简单叠加进程与 BLAS 线程。

参数以[速查表](CLI_REFERENCE_CN.md)、入口 `--help` 和 `config.py` 为准。PCA 维数须在训练折内选择，不能用全库表现反向选择训练参数。

| 变更 | 通常需要重跑 |
| --- | --- |
| 器件实验数据 | 桥接、最终模型、推荐 |
| 候选与量子记录增补 | 必要计算、重新认证；训练输入变化时更新相应 embedding/模型 |
| Mordred 计算或原始缓存合同 | 描述符、最终模型、推荐 |
| 原始量子算法或合同 | 相关校准与量子记录、认证及受影响的模型 |
| 仅推荐选择规则 | 用兼容模型重新预测/选择并验证结果 |
| 仅界面显示 | 界面检查，无须重训模型 |

## 7. 查看结果与发布

以下命令从 `pool_bo/` 父目录运行。独立查看器使用 PyQt5 或 PyQt6；3D 结构对比还需要 QtWebEngine，且 WSL 下须有可用的图形桌面。

### 7.1 查看 xTB/DFT 结构对比

打开全部已登记 DFT 分子的结构对比：

```bash
python -m pool_bo.scripts.dft_xtb_structure_viewer
```

只查看一个或多个分子，使用实际 `mol_id`，多个值用英文逗号分隔：

```bash
python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id "<mol_id>"
python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id "<mol_id_1>,<mol_id_2>"
```

界面显示 DFT 与 xTB 三维结构及对齐 RMSD，可按分子标识与 RMSD 类别筛选。只检查结构配对并输出 CSV，不打开图形窗口：

```bash
python -m pool_bo.scripts.dft_xtb_structure_viewer --audit-only
python -m pool_bo.scripts.dft_xtb_structure_viewer --mol-id "<mol_id>" --audit-only --output-dir outputs/viewers/dft_xtb/manual_check_01
```

默认报告写入 `outputs/viewers/dft_xtb/run_vN/`；显式输出目录须尚不存在。此操作读取已有结构并写配对审计，不运行新的 DFT/xTB 计算。

输入需要已登记的 DFT 目录、身份文件，以及对应共享 xTB/XYZ。发布包没有原始 DFT 作业，仅恢复训练 XYZ 不足以完成 DFT 对比；缺失或身份不匹配会在审计中报告。

### 7.2 查看推荐分子

查看有效运行的入选及备用推荐：

```bash
python -m pool_bo.scripts.recommendation_viewer --run-dir latest
```

查看指定的完整运行：

```bash
python -m pool_bo.scripts.recommendation_viewer --run-dir "outputs/predictions/<run_version>"
```

`--samples 0` 不限制加载数量，`--page-size` 控制每页卡片数。界面支持 `mol_id`、SMILES 和头基筛选。查看器读取已有结果。

恢复发布资产后，查看器读取其中的推荐运行。加载器会检查运行及选择合同。

| 文件 | 查看内容 |
| --- | --- |
| `candidate_recommendations.csv` | 正式推荐分子与预测值 |
| `candidate_recommendation_reserve.csv` | 备用推荐 |
| `candidate_predictions_raw.csv` | 全部候选预测 |
| `commercial_recommendation_sources.csv` | 按 `mol_id` 关联商品、供应商与 CAS 来源。使用认证分子库且没有本地目录时，仅关联发布包中匹配的商品记录。 |
| `paired_refits.npz` | 训练子集、候选标识及配对重拟合结果 |
| `prediction_numeric_guard.json` | 数值界限、合格预测数和越界预测数 |
| `recommendation_selection_summary.json` | 入选数量、排序依据及配对重拟合文件的校验值 |

### 7.3 查看虚拟库和商业库

```bash
python -m pool_bo.scripts.virtual_library_viewer --samples 0 --page-size 24
python -m pool_bo.scripts.commercial_library_viewer --samples 0 --page-size 24
```

默认读取受管理的清单。也可指定符合所需身份格式的清单：

```bash
python -m pool_bo.scripts.virtual_library_viewer --virtual-library data/state/virtual_library.csv
python -m pool_bo.scripts.commercial_library_viewer --commercial-library "<commercial_molecules.csv>"
```

独立查看器为受管理的清单提供结构卡片、搜索、头基筛选及分页功能。清单导入方法见第 3.1 节。查看数据包中的认证候选时，可按第 7.4 节打开已保存的全库结果。

### 7.4 从浏览器查看

按第 4 节启动浏览器工作站，打开 `http://127.0.0.1:8766/`。“全库结果与查看器”合并展示已保存的预测分布、结果文件及分子查看功能。本次单分子结果在全库图中突出显示，点击可查看结构。通过“分子绘制”输入结构。

分子查看器分页显示卡片，结构图在卡片可见时加载。“推荐分子”仅在推荐与全库图属于同一次有效正式运行时叠加入选分子位置；点击彩色点可在四组推荐卡片上方展开结构。运行不一致时不叠加，但仍可浏览卡片。卡片详情保留完整记录、DFT/xTB 对比和修复标注。“已实验分子”读取 `training_data.csv` 的实验身份和原始测量，并另按实验编号核对 `device_data.csv` 中是否有器件记录；训练表成员身份不等于已完成器件测试。

“结果解读”使用本地训练时生成的可选诊断文件，位于模型目录的 `diagnostics/06_explainability/` 下。点击主成分可查看按载荷绝对值排序的原始特征。界面保留载荷符号，默认显示前 15 项，可展开全部。载荷符号不表示性能效应或预测贡献。方差加权 PCA 投影仅反映结构分布。分享排序和释义前须预览并确认。

### 7.5 其他诊断入口

修复登记查看器与普通库查看器不同，可保存人工标记；操作前确认登记文件和输出位置。其他诊断的筛选参数见帮助：

```bash
python -m pool_bo.scripts.repair_registry_viewer --samples 0 --page-size 24
python -m pool_bo.scripts.repair_registry_viewer --all
python -m pool_bo.scripts.anomaly_report --dry-run
python -m pool_bo.scripts.anomaly_report
python -m pool_bo.scripts.audit_volpol_integrity --workers 1
```

`--all` 包括修复登记中的终态记录。异常报告的 `--dry-run` 只扫描打印，不写报告；普通运行会写报告和修复清单。VolPol 审计读取共享缓存并写详细报告/修复列表到 `data/integrity/`，不修改原始量子记录；`--workers 1` 用于串行排查。

`scripts/multiwfn_repair.py` 是修复流程调用的工具模块，没有独立命令行入口；需要修复时使用 `repair_dataset`。

### 7.6 发布已验证的结果

在本地创建发布包时，准备空的 `release/` 目标目录及相互匹配的模型、桥接和筛选文件。发布程序从 `data/state/fixed/calibration/` 读取校准参数。

```bash
python -m pool_bo.scripts.publish_release
python -m pool_bo.scripts.publish_release --execute
python -m pool_bo.scripts.publish_release --check
```

第一条命令预览所选文件。`--execute` 复制文件并生成清单。`--check` 核验文件及恢复路径。分享发布包时一并保留清单和 Git LFS 模型文件。

## 8. 常见故障定位

| 现象 | 首先检查 |
| --- | --- |
| 找不到 `pool_bo` | 是否位于包目录父目录，文件夹是否仍叫 `pool_bo` |
| 找不到 xTB/Multiwfn | `check_paths` 与外部资源环境变量 |
| 找不到训练认证或 XYZ | 数据包是否恢复，来源与认证是否对应 |
| 模型合同不匹配 | 模型版本、量子签名、校准与描述符合同，不直接修改版本字符串 |
| OOF 门槛失败 | 保存的 OOF CSV、真实指标及输入，保留失败诊断 |
| GPU 不可用或显存不足 | CUDA、基座资源、其他计算进程和批量设置 |
| 量子失败记录未被重试 | 是否显式使用所选库的 `--retry-failed` |
| 恢复/发布拒绝覆盖 | 目标是否已有数据；换用干净副本，不删除正式数据来绕过 |
| 界面未显示结果 | 后端运行目录、模型/结果版本与任务状态 |

先读 `outputs/logs/` 和对应模型/运行目录的清单。故障定位时不要清空整个 `data/state/` 或 `outputs/`。

## 9. Uni-Mol2 全库推理与结果校验

```bash
python -m pool_bo.unimol2_predictor.fullpool_inference --version unimol2_v1 --state-dir data/state/fixed/unimol2 --chunk-size 500
python -m pool_bo.unimol2_predictor.manifest_validator --state-dir pool_bo/data/state/fixed/unimol2/u3b_r2 --validate-only
```

第一条命令执行 GPU 推理并保存分块结果，默认可续跑；`--no-resume` 关闭续跑。第二条校验已有 `active_manifest.json` 和分块记录。器件性能预测及推荐仍由 `core.run_pipeline` 执行。

推理入口在状态目录的 `u3b_r2/` 子目录保存 `active_manifest.json`。独立校验器直接读取文件系统路径，因此示例包含 `pool_bo/` 前缀和该子目录。输入几何、目标定义及版本须一致。校验已有结果时使用 `--validate-only`。

## 10. 实验批次比较

从包含 `pool_bo/` 的父目录运行：

```bash
python -m pool_bo.core.batch_comparison
python -m pool_bo.core.batch_comparison --execute
```

第一条命令准备输入快照和命令清单。第二条在按版本号命名的目录中依次运行两套桥接、训练和候选预测；不续跑或覆盖准备目录。两者使用已配置训练参数和就绪检查。

| 场景 | 训练记录 | 器件记录 |
| --- | --- | --- |
| `batch1` | `batch=1` | `Batch=1`，包含该批 REF |
| `batch1_2` | `batch` 为 1、2 | `Batch` 为 1、2，包含两批 REF |

第一批分子在第二轮补测的器件记录只进入合并版。器件表保留原始列名及重复测量表头。`batch` 只作元数据，不进入模型特征。

每次比较在 `outputs/batch_comparison/` 下保留两套输入、桥接、模型和预测结果。`manifest.json` 记录快照、哈希、命令和步骤状态；`comparison.json` 汇总已生成结果。失败时保留已完成产物。

各桥接以 `--no-activate` 保存独立的 `target_state.json`。训练和预测通过 `--target-state` 引用它，不更新全局目标。单独使用某套模型时，以 `--csv`、`--target-state` 和 `--model-dir` 指定对应输入、目标和模型。

OOF 指标基于各套桥接标签，不代表端到端器件留出验证。标签变化和共同 `mol_id` 的预测差异分别报告，以区分校准与样本增补的影响；两套候选资格和排名可以不同。本流程不训练 MoLlama/Uni-Mol2，也不发布到 `release/`。
