# 外部科学依赖

[English](SCIENTIFIC_DEPENDENCIES.md) | [项目说明](README_CN.md) | [模型来源](MODEL_PROVENANCE_CN.md) | [版本与哈希清单](scientific_dependencies.json)

这些工具需单独安装。本仓库不分发其可执行程序、Python 包或 AIMNet2 权重。第三方条款独立于项目的 PolyForm 许可证。

## 用途与已核验版本

| 组件 | 已核验版本 | 在本流程中的作用 |
| --- | --- | --- |
| xTB | 6.7.1，Conda 构建 `h8876d29_4` | GFN2-xTB/ALPB(DMF) 构象筛选、几何优化、单点、原子电荷及键级 |
| xTB Python 接口 | `xtb-python` 22.1，Conda 构建 `py312h66e93f0_2` | 计算环境中的可选库。量子流程直接调用 `xtb` 可执行文件。 |
| Multiwfn | 2026.6.2，依据可执行文件内嵌版本标识 | ESP、ALIE、ADCH、轨道加权 Fukui 指数及原子体积/极化率等波函数分析 |
| AIMNet2 计算器 | `aimnet2calc` 0.0.1，提交 `dee75c42d30a14989acc212233c9b7c76fb0e764`；核验环境使用 ASE 3.28.0 | 构象能量预筛与预弛豫；最终量子性质由 xTB/Multiwfn 计算 |

版本与哈希对应 2026-09-12 核验的环境；核验时未运行分子计算。该记录不能确定每条训练数据使用的软件版本。二进制哈希仅对应核验的 Linux 构建。

## xTB 及其 Python 接口

[xTB](https://github.com/grimme-lab/xtb/tree/v6.7.1) 和 [xtb-python](https://github.com/grimme-lab/xtb-python) 均采用 **LGPL-3.0-or-later**，商业使用及再分发须遵守该许可。从上游或 Conda-forge 获取程序；核验构建与哈希见清单。

## Multiwfn

Multiwfn 采用[官方下载页中的作者自定条款](http://sobereva.com/multiwfn/download.html)。2026-09-12 核对的条款允许学术与商业用途免费使用、分发原始或修改后的代码，并允许作为商业代码中的免费组件分发。出售修改版须事先取得原作者 Tian Lu 同意。这些条款未标为 MIT 或 Apache。

官方条款要求在使用 Multiwfn 或纳入其代码时引用下表两篇论文，并按实际方法补充引用。

核验的 2026.6.2 可执行文件旁没有许可证文件。官方网页在 2026-09-12 公布上述条款，但无法据此核实该安装包随附的条款。应保留可执行程序随附的许可和引用文件。

## AIMNet2 代码与预训练模型

[核验的计算器代码](https://github.com/isayevlab/AIMNet2/tree/dee75c42d30a14989acc212233c9b7c76fb0e764)采用 [MIT 许可证](https://github.com/isayevlab/AIMNet2/blob/dee75c42d30a14989acc212233c9b7c76fb0e764/LICENSE)。项目调用 `aimnet2calc.aimnet2ase.AIMNet2ASE("aimnet2")`，其别名指向作者[模型库](https://github.com/zubatyuk/aimnet-model-zoo/tree/aeb1d48c04945376b0a55ccf06546ff98f4f6ac5)中的 `aimnet2/aimnet2_wb97m_0.jpt`。核验文件为 11,599,829 字节，与上游 Git blob 一致；SHA-256 见清单。该文件是上游预训练势。

[模型库快照](https://github.com/zubatyuk/aimnet-model-zoo/tree/aeb1d48c04945376b0a55ccf06546ff98f4f6ac5)没有该 `.jpt` 权重的单独许可文件。其再分发条款未经核实；本仓库不分发该权重。

已核验的流程使用上述计算器提交与模型文件。缺少文件时，别名加载器可能从上游 `main` 下载；所得文件应按清单核验。

## 科学引用

报告结果时，引用实际使用的工具与方法：

| 用途 | 文献 |
| --- | --- |
| xTB 程序与 GFN 方法 | Bannwarth 等，*WIREs Computational Molecular Science*，11，e1493。[DOI: 10.1002/wcms.1493](https://doi.org/10.1002/wcms.1493) |
| GFN2-xTB | Bannwarth、Ehlert 和 Grimme，*Journal of Chemical Theory and Computation*，2019，15，1652-1671。[DOI: 10.1021/acs.jctc.8b01176](https://doi.org/10.1021/acs.jctc.8b01176) |
| ALPB 溶剂化 | Ehlert 等，*Journal of Chemical Theory and Computation*，2021，17，4250-4261。[DOI: 10.1021/acs.jctc.1c00471](https://doi.org/10.1021/acs.jctc.1c00471) |
| Multiwfn，必需引用 | Lu 和 Chen，*Multiwfn: A multifunctional wavefunction analyzer*，*Journal of Computational Chemistry*，2012，33，580-592。[DOI: 10.1002/jcc.22885](https://doi.org/10.1002/jcc.22885) |
| Multiwfn，必需引用 | Lu，*A comprehensive electron wavefunction analysis toolbox for chemists, Multiwfn*，*Journal of Chemical Physics*，2024，161，082503。[DOI: 10.1063/5.0216272](https://doi.org/10.1063/5.0216272) |
| AIMNet2 | Anstine、Zubatyuk 和 Isayev，*Chemical Science*，2025，16，10228-10244。[DOI: 10.1039/D4SC08572H](https://doi.org/10.1039/D4SC08572H) |

xTB 文献依据其[官方引用清单](https://github.com/grimme-lab/xtb/blob/v6.7.1/README.md#citations)。论文引用不替代软件或模型许可。
