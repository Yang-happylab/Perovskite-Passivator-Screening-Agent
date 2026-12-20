# 量子化学描述符参考

[English](README.md)

运行依赖的版本、上游许可和引用见[科学依赖说明](../SCIENTIFIC_DEPENDENCIES_CN.md)。

## 范围与目标契约

Uni-Mol2 回归头预测 50 项未经 DFT 校准的标量性质。[训练数据包](../data/training/baseline_v1/README_CN.md)包含 23,767 个经认证的阳离子及其固定构象的 XYZ 坐标。

[inference_bundle.json](../release/models/unimol2/unimol2_v1/inference_bundle.json) 记录了目标顺序和模型签名。

- 模型契约 `unimol2_xtb50_m2_q3_v1`
- 量子签名 `qf_d21c436ec4a8f6e683e656f5`
- 分块模式 `head_tail_fraction_v2`
- 几何签名 `xtb_reference_u1a2_v1`
- 目标模式 `quantum_v3`，清单签名 `3a59abe1c08d572b05e04689a62d2702`
- v1 量子认证批次

配套文件包括[回归头权重](../release/models/unimol2/unimol2_v1/best.pt)、[数据划分清单](../release/models/unimol2/unimol2_v1/split_manifest.json)和[模型发布记录](../release/models/unimol2/releases/unimol2_v1.json)。恢复后的目标定义位于 `data/state/fixed/unimol2/target_manifest.json`。

## 固定构象数据集与独立计算

随包提供的 xTB 标签来自 ALPB(DMF) 溶剂模型下的 GFN2-xTB 单点计算，体系电荷为 `+1`，自旋多重度为 1。每个 XYZ 结构均保持内部几何不变，将包括氢在内的全原子几何中心平移至坐标原点。依据分子连接关系和原子映射确定头尾分区。23,707 个结构匹配了相应的 Multiwfn 描述符，另有 60 个结构重新提取了描述符。

独立计算时，`generation.compute_pool_xtb.calculate_raw_quantum` 按以下步骤处理每个单价阳离子。

1. 生成带显式氢的三维构象，使用以埃为单位的 XYZ 坐标，按 GFN2-xTB/ALPB(DMF) 单点能排序。
2. 对电荷为 `+1` 的候选构象采用相同方法优化，按收敛能量选择构象。
3. 读取优化结果的总能量、前线轨道能、Mulliken 原子电荷和 Wiberg 键级，再对平移至几何中心的固定构象计算总偶极矩。
4. 通过有界电子温度扫描生成 `molden.input`。
5. 运行 Multiwfn ESP、ALIE、原子体积与极化率、ADCH 和轨道加权 Fukui 分析。
6. 对带显式氢的分子进行头尾分区，并按 `head_tail_fraction_v2` 归一化。
7. 按分子身份和量子签名将性质存入 `data/state/calculation/` 下的数据库。

固定构象数据库 `data/state/fixed/shared_quantum_cache.sqlite` 以只读方式访问。50 项目标包括 31 项 Multiwfn 性质和 19 项 xTB 性质。

## 单位与约定

- `Eh` 表示 Hartree。
- `eV` 表示电子伏特。
- `e` 表示元电荷单位。
- `Bohr^2` 和 `Bohr^3` 分别表示原子单位面积和体积。
- `a.u.` 表示性质生成程序报告的原子单位。
- Wiberg 键级、Fukui 指数、分数以及 `mwfn_ESP_nu` 均无量纲。
- `D` 表示 Debye。离子偶极矩随坐标原点而变。Uni-Mol2 和性能模型均使用以全原子几何中心为原点的偶极矩模长。

## Uni-Mol2 预测目标

编号遵循 `inference_bundle.json` 中的顺序。50 项目标中有 47 项覆盖全部 23,767 个结构。`mwfn_ALIE_Ibar` 有 13,986 个有限标签，两项 N-H Wiberg 键级统计各有 22,440 个有限标签。训练时按目标分别掩蔽缺失标签。

### Multiwfn ADCH 电荷

ADCH 表示原子偶极矩校正的 Hirshfeld 电荷。原子值按包含显式氢的 head 和 tail 集合聚合。

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 1 | `mwfn_ADCH_head_max` | e | head 集合中最大的原子 ADCH 电荷。 |
| 2 | `mwfn_ADCH_head_sum` | e | head 集合中原子 ADCH 电荷之和。 |
| 3 | `mwfn_ADCH_tail_min` | e | tail 集合中最小的原子 ADCH 电荷；空 tail 记为零。 |
| 4 | `mwfn_ADCH_tail_sum` | e | tail 集合中原子 ADCH 电荷之和；空 tail 记为零。 |

### Multiwfn ALIE

ALIE 是 Multiwfn 在分子表面计算的平均局部离子化能。

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 5 | `mwfn_ALIE_Ibar` | eV | 分子表面 ALIE 的总体平均值。 |
| 6 | `mwfn_ALIE_Is_max` | eV | 分子表面 ALIE 最大值。 |
| 7 | `mwfn_ALIE_Is_min` | eV | 分子表面 ALIE 最小值。 |

### Multiwfn 轨道加权 Fukui 描述符

解析器读取 Multiwfn 的原子凝聚轨道加权 `f+`、`f-`、`f0` 和双描述符，均无量纲。`Dualf` 存储绝对值最大值。`mwfn_f_minus_head_max` 虽含 `max`，实际存储 head 集合中最小的 `f-` 值。

| 编号 | 字段 | 定义 |
|---:|---|---|
| 8 | `mwfn_Dualf_head_max` | head 集合中双描述符绝对值的最大值。 |
| 9 | `mwfn_Dualf_tail_max` | tail 集合中双描述符绝对值的最大值；空 tail 记为零。 |
| 26 | `mwfn_f_minus_head_max` | head 集合中最小、也就是最负的 `f-` 值。 |
| 27 | `mwfn_f_minus_head_sum` | head 集合中 `f-` 值之和。 |
| 28 | `mwfn_f_plus_head_max` | head 集合中最大的 `f+` 值。 |
| 29 | `mwfn_f_plus_head_sum` | head 集合中 `f+` 值之和。 |
| 30 | `mwfn_f_plus_tail_max` | tail 集合中最大的 `f+` 值；空 tail 记为零。 |
| 31 | `mwfn_f_zero_head_max` | head 集合中最大的 `f0` 值。 |

### Multiwfn 分子表面 ESP

这些字段来自 Multiwfn 分子表面静电势分析。`sigma2` 字段是相应区域的方差，单位如下表所示。

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 10 | `mwfn_ESP_Pi` | eV | Multiwfn 报告的分子极性指数。 |
| 11 | `mwfn_ESP_Vbar` | kcal/mol | 分子表面静电势的总体平均值。 |
| 12 | `mwfn_ESP_Vs_max` | kcal/mol | 分子表面静电势最大值。 |
| 13 | `mwfn_ESP_Vs_min` | kcal/mol | 分子表面静电势最小值。 |
| 14 | `mwfn_ESP_nu` | 无量纲 | Multiwfn 报告的电荷平衡参数。 |
| 15 | `mwfn_ESP_sigma2_minus` | (kcal/mol)^2 | 负静电势表面区域的方差。 |
| 16 | `mwfn_ESP_sigma2_plus` | (kcal/mol)^2 | 正静电势表面区域的方差。 |
| 17 | `mwfn_ESP_sigma2_tot` | (kcal/mol)^2 | 分子表面静电势总体方差。 |

### Multiwfn 原子体积与极化率

Multiwfn 使用分子中实际存在元素的参考文件计算有效原子体积和原子极化率。流程分别对 head、tail 和整个分子的原子值求和。分数字段由分块归一化器生成。

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 18 | `mwfn_Pol_head` | a.u. | head 集合中原子极化率之和。 |
| 19 | `mwfn_Pol_head_fraction` | 无量纲 | `mwfn_Pol_head / mwfn_Pol_total`，限制在 `[0, 1]`。 |
| 20 | `mwfn_Pol_tail` | a.u. | tail 集合中原子极化率之和；空 tail 记为零。 |
| 21 | `mwfn_Pol_total` | a.u. | 整个分子的原子极化率之和。 |
| 22 | `mwfn_Vol_head` | Bohr^3 | head 集合中有效原子体积之和。 |
| 23 | `mwfn_Vol_head_fraction` | 无量纲 | `mwfn_Vol_head / mwfn_Vol_total`，限制在 `[0, 1]`。 |
| 24 | `mwfn_Vol_tail` | Bohr^3 | tail 集合中有效原子体积之和；空 tail 记为零。 |
| 25 | `mwfn_Vol_total` | Bohr^3 | 整个分子的有效原子体积之和。 |

### xTB Mulliken 电荷与偶极矩

对项目支持的单价阳离子，头基和尾基电荷均有记录时，两者之和与 +1 e 的差值应在 0.01 e 以内。认证还检查原子电荷最大值和最小值的顺序，并用 100 e 的绝对值上限识别严重数值损坏。可选电荷标签缺失时，训练按掩码跳过。

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 32 | `xtb_Charge_head_sum` | e | head 集合中 xTB Mulliken 电荷之和。 |
| 33 | `xtb_Charge_max` | e | 原子级 xTB Mulliken 电荷最大值。 |
| 34 | `xtb_Charge_min` | e | 原子级 xTB Mulliken 电荷最小值。 |
| 35 | `xtb_Charge_tail_sum` | e | tail 集合中 xTB Mulliken 电荷之和；空 tail 记为零。 |
| 36 | `xtb_Dipole` | D | 包含原子偶极贡献的总分子偶极矩模长，取 xTB 最后一个偶极矩区块中 `full` 行的第 4 个数值。 |

### xTB 能量与前线轨道

解析器从 xTB 最终轨道表读取前线轨道能量，单位为 eV。令 `H = xtb_HOMO`、`L = xtb_LUMO`、`chi = -(H + L) / 2`、`eta = (L - H) / 2`。xTB 单独汇报的能隙保留了比轨道表更多的有效数字。

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 37 | `xtb_Electrophilicity` | eV | 当 `abs(eta) > 1e-12` 时，等于 `chi^2 / (2 * eta)`。 |
| 38 | `xtb_Energy` | Eh | 固定构象的 GFN2-xTB 单点总能量。 |
| 39 | `xtb_Fermi` | eV | 前线轨道能量中点的负值，由轨道能量计算得到 `-(H + L) / 2`。 |
| 40 | `xtb_Gap` | eV | xTB 最终汇总中报告的 HOMO-LUMO 能隙。 |
| 41 | `xtb_HOMO` | eV | 最高占据分子轨道能量。 |
| 42 | `xtb_HOMO_m1` | eV | 紧邻 HOMO 下方的占据轨道能量。 |
| 43 | `xtb_HOMO_m2` | eV | HOMO 下方第二个占据轨道的能量。 |
| 44 | `xtb_LUMO` | eV | 最低未占据分子轨道能量。 |
| 45 | `xtb_LUMO_p1` | eV | 紧邻 LUMO 上方的未占据轨道能量。 |
| 46 | `xtb_LUMO_p2` | eV | LUMO 上方第二个未占据轨道的能量。 |

### xTB Wiberg 键级汇总

解析器从固定构象的稀疏 WBO 文件读取键级，按无序原子对统计键级严格大于 0.1 的 C-N 和 N-H 原子对。每类原子对至少有一对满足条件时才计算均值和总和。缺失标签在训练时予以掩蔽。[xTB 6.7.1 的 WBO 输出](https://github.com/grimme-lab/xtb/blob/v6.7.1/src/main/property.F90#L227-L232)

| 编号 | 字段 | 单位 | 定义 |
|---:|---|---|---|
| 47 | `xtb_WBO_CN_avg` | 无量纲 | 所收集 C-N Wiberg 键级的平均值。 |
| 48 | `xtb_WBO_CN_sum` | 无量纲 | 所收集 C-N Wiberg 键级的总和。 |
| 49 | `xtb_WBO_NH_avg` | 无量纲 | 所收集 N-H Wiberg 键级的平均值。 |
| 50 | `xtb_WBO_NH_sum` | 无量纲 | 所收集 N-H Wiberg 键级的总和。 |

## Head/tail 分块契约

分块在带显式氢的 RDKit 分子上完成。head SMARTS 匹配给出 head 重原子，与这些原子直接相连的氢也归入 head，其余所有原子归入 tail。

| 存储的 head ID | 显示名称 | 主要分块 SMARTS |
|---:|---|---|
| 1 | 铵基 | `[NH3+]` |
| 2 | 脒基 | `[NH2+]=CN` |
| 3 | 胍基 | `NC(=[NH2+])N` |
| 4 | 双胍基 | `N~C(~N)~N~C(~N)~N` |

head 类型 4 有额外 SMARTS，兼容受支持的共振和电荷表示。实际分块以 SMARTS 匹配为准。

空 tail 是有效的分子拓扑。在 `head_tail_fraction_v2` 下：

- tail 的可加量和适用的 tail 极值记为 `0`；
- 当对应总量有限且非零时，`mwfn_Vol_head_fraction` 和 `mwfn_Pol_head_fraction` 为 `1`；
- head 与 total 的体积或极化率必须在归一化器容差内一致；
- 结果记录 tail 原子数为零，并设置 `fragment_tail_present = 0`。

## 额外原始属性与记录字段

数据库还保存分块元数据和用于筛选的三维描述符。这些字段独立于 Uni-Mol2 的 50 项预测目标。

| 字段组 | 含义 | 存储或用途 |
|---|---|---|
| `mwfn_ESP_S_plus`、`mwfn_ESP_S_minus` | 正静电势和负静电势表面面积，单位为 Bohr^2。 | 独立计算时 Multiwfn 解析器的可选输出。 |
| `mwfn_ESP_S_plus_ratio` | 当两个面积均有记录且为正时，为 `S_plus / (S_plus + S_minus)`。 | 可选的表面积派生描述符。 |
| `fragment_head_atom_count`、`fragment_tail_atom_count`、`fragment_tail_present` | 包括显式氢的原子数及尾基存在标记。 | `props_json` 中的分区元数据。 |
| `SUP_PMI1`、`SUP_PMI2`、`SUP_PMI3` | RDKit 主惯性矩。 | `d3d_json` 中的筛选描述符。 |
| `SUP_NPR1`、`SUP_NPR2`、`SUP_PMI_ratio12`、`SUP_PMI_ratio13`、`SUP_PMI_ratio23`、`SUP_PMI_spherocity` | 归一化或派生的惯性形状比值。 | `d3d_json` 中的筛选描述符。 |
| `SUP_MolVolume`、`SUP_Asphericity`、`SUP_Eccentricity`、`SUP_RadiusOfGyration`、`SUP_InertialShapeFactor` | RDKit 分子体积及形状描述符。 | `d3d_json` 中的筛选描述符。 |
| `SUP_3D_max_pair_dist`、`SUP_3D_donor_acceptor_dist_mean`、`SUP_3D_donor_acceptor_dist_std`、`SUP_3D_donor_acceptor_dist_min`、`SUP_3D_Nplus_Cl_dist` | 最大原子间距、氮氧原子集合内各原子对的距离统计及正电氮原子与氯原子之间的距离，单位为埃。 | 所需原子存在时存入 `d3d_json`。 |

`molden_metadata_json` 中的 `fixed_geometry` 记录 XYZ 文件的 SHA-256、量子签名、Multiwfn 数据来源及原子电荷总和。固定构象性质记录不含表面积和 `cal_*` 字段。性能建模时另行应用 DFT 校准。

## 定义依据

- xTB 性质生成及 head/tail 映射：`quantum/xtb_properties.py`
- xTB 输出及辅助文件解析：`quantum/xtb_parsing.py`
- Multiwfn 分析及解析器：`quantum/multiwfn_descriptors.py`
- 分块归一化及空 tail 规则：`quantum/fragment_descriptors.py`
- 原始性质集成：`generation/compute_pool_xtb.py`
- 目标纳入和排除规则：`unimol2_predictor/target_discovery.py` 与 `unimol2_predictor/config.py`
- 发布的目标清单见 [inference_bundle.json](../release/models/unimol2/unimol2_v1/inference_bundle.json)
