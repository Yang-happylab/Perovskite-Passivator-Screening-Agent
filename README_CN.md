# 钙钛矿钝化剂筛选 Agent

[English](README.md)

本项目面向铵基、脒基、胍基和双胍基钙钛矿钝化剂，结合候选结构、量子性质与器件实验数据建模。Strength 表示初始 PCE 增益，Stability_AUC 表示时间归一化保持面积，两者均以同批 REF 为参照。仓库包含源码、认证训练数据、校准与模型资产，以及基于已发布实验输入建立的器件目标桥接、性能预测模型和推荐结果，并提供浏览器界面。预测结果需经器件实验验证。

## 科学流程

1. **候选库构建。** 虚拟库整合 PubChem、ChemSpider 检索结果、片段重组结构，以及基于认证结构训练的 MoLlama 生成分子及其 R 基移植变体。商业库由供应商目录整理。候选结构经过校验、身份统一与去重。
2. **量子性质计算。** 基于三维结构，使用 GFN2-xTB 和 Multiwfn 计算描述符，并依据 DFT 参考结果校准部分性质。认证结构与量子记录用于训练 Uni-Mol2 快速性质预测模型。
3. **器件目标构建。** 以同批 REF 定义 Strength 和 Stability_AUC。利用全部配对的器件重复测量拟合线性映射，将实验表征转换为分子级训练标签。
4. **性能模型训练。** 两个目标均使用分子和量子描述符，在各训练折内拟合特征筛选、标准化与 PCA。每个目标最多评估 20 个主成分。
5. **候选推荐。** 商业库和虚拟库分别按相对风险分组。在各组前三个 Pareto 层内，根据成对重拟合结果，稳健型按两项目标同时改善的频率排序，探索型按两项正增益乘积的均值排序。筛选时保持结构多样性，已实验分子单列。
6. **后验评估。** 将新增器件实测与指定全库预测批次配对，比较候选排序及实测性能。

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `generation/`、`mollama/` | 候选库构建与分子生成模型 |
| `quantum/`、`calibration/` | 量子性质计算与参考校准 |
| `unimol2_predictor/` | 快速量子性质预测模型 |
| `core/` | 器件目标、性能模型与候选推荐 |
| `gui/`、`vendor/` | 浏览器界面与本地资源 |
| `scripts/` | 运行、检查及结果查看入口 |
| `data/inputs/`、`data/training/baseline_v1/` | 实验输入与认证训练数据包 |
| `release/` | 校准、分子生成与性能模型、器件桥接和推荐资产 |

## 主流程

使用 Linux/WSL、Python 3.12 和 Git LFS。按[操作手册](OPERATIONS_CN.md)准备环境。首次下载与恢复在项目父目录执行。

```bash
git lfs install
git clone https://github.com/Yang-happylab/Perovskite-Passivator-Screening-Agent.git pool_bo
git -C pool_bo lfs pull
conda create -n BO_env python=3.12 pip -y
conda activate BO_env
python -m pip install -r pool_bo/requirements-screening.txt
python -m pip install --no-deps mordred==1.2.0
python -m pool_bo.scripts.publish_release --check
python -m pool_bo.scripts.publish_release --restore --execute
tar --keep-old-files -xzf pool_bo/data/training/baseline_v1/training_state.tar.gz -C pool_bo
tar --keep-old-files -xzf pool_bo/data/training/baseline_v1/xyz_structures.tar.gz -C pool_bo
```

可选的浏览器工作台使用 `python -m pool_bo.gui.browser_workstation` 启动。单分子快速预测还需准备对应基座模型。

在浏览器工作台中选中分子或在对话中粘贴 SMILES，即可要求预测或运行本机 xTB、CREST 和 Gaussian 计算。配置见[对话计算](OPERATIONS_CN.md#41-对话计算)。

## 从认证数据运行筛选

在同一父目录依次构建器件目标、训练两个性能模型并筛选候选。商业库和虚拟库取自认证分子身份表的 `library_membership` 字段，以 `mol_id` 去重。所需 Python 包、替换实验输入及从原始来源建库的步骤见[操作手册](OPERATIONS_CN.md)。

```bash
python -m pool_bo.scripts.build_strength_stability --check-inputs
python -m pool_bo.scripts.build_strength_stability
python -m pool_bo.core.train_model --nested-ensemble --ensemble-size 50
python -m pool_bo.core.run_pipeline --model-dir latest --candidate-source certified --preflight-only
python -m pool_bo.core.run_pipeline --model-dir latest --candidate-source certified
```

在浏览器工作站的“全库结果与查看器”中查看推荐结果，也可使用 `python -m pool_bo.scripts.recommendation_viewer --run-dir latest`。

使用随仓库提供的 `data/inputs/posterior_device.csv` 和已恢复的预测结果执行[后验评估](OPERATIONS_CN.md#37-后验器件评估)。输入表已包含配对所需的分子 ID。

```bash
python -m pool_bo.core.posterior_evaluation --run-dir "outputs/predictions/run_v1"
```

各阶段的结果在 `outputs/` 下分别递增编号。发布的预测模型为 `train_v1`，对应的筛选结果为 `run_v1`。筛选清单记录实际使用的模型。恢复训练状态、来源准备、完整训练顺序和运行前检查见[操作手册](OPERATIONS_CN.md)；参数见[命令行速查](CLI_REFERENCE_CN.md)。训练数据、基座模型、发布资产及外部程序分别见[训练数据说明](data/training/baseline_v1/README_CN.md)、[模型来源](MODEL_PROVENANCE_CN.md)、[发布资产说明](release/README_CN.md)和[科学依赖](SCIENTIFIC_DEPENDENCIES_CN.md)。

## 许可

原创源码采用 [PolyForm Noncommercial 1.0.0](LICENSE)（[中文参考](LICENSE_CN.md)）。非商业用途及许可列明的教育、公共研究等机构可按条款使用；许可范围外的商业使用须事先取得书面授权。第三方模型与资产遵循各自许可。

## 引用

本仓库提供一篇正在同行评审的论文所用的配套代码与数据。
