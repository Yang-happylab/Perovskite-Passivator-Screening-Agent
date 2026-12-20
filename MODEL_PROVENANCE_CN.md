# 模型来源

[English](MODEL_PROVENANCE.md) | [项目说明](README_CN.md) | [机器可读清单](model_sources.json)

## 分发模型

外部运行依赖及需单独获取的 AIMNet2 预训练势见[科学依赖说明](SCIENTIFIC_DEPENDENCIES_CN.md)。

| 组件 | 上游基座 | 本项目版本 | 分发内容 |
| --- | --- | --- | --- |
| MoLlama | `acharkq/MoLlama` | `mollama_v1` | LoRA 适配器、配置与分词器 |
| Uni-Mol2 | `dptech/Uni-Mol2`，84M | `unimol2_v1` | 训练后的 50 目标回归头、推理元数据和数据划分清单 |

MoLlama 适配器采用 LoRA（rank 16、alpha 32、dropout 0.1），作用层见 `adapter_config.json`。记录的 PEFT 版本为 0.19.1。[训练语料](data/training/baseline_v1/README_CN.md)包含 18,968 个单组分阳离子。SELFIES 编码后得到 17,070 条训练序列和 1,897 条验证序列。

Uni-Mol2 使用冻结的 84M 基座提取 768 维嵌入。回归头预测 50 项标量性质。用于训练和评估的认证数据集包含 23,767 个固定构象。训练集、验证集和测试集分别包含 19,013、2,377 和 2,377 个分子。推理需使用该基座及 `unimol_tools==0.1.6`。加载器按推理包中的记录核对基座哈希。

## 固定基座文件

| 基座 | 上游 revision | 文件及大小 | SHA-256 |
| --- | --- | --- | --- |
| MoLlama | `0d2611cf87e9a046d8e97411ea48416270ccd3df` | `model.safetensors`，1,939,548,640 字节 | `683b7242aa7d655d0e9ccaa7faf80b72c798c8ebe453837c41c0b845073a92d1` |
| Uni-Mol2 84M | `bf37d253c0f5ac61f468137eb00059978a104ff0` | `modelzoo/84M/checkpoint.pt`，336,632,021 字节 | `5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35` |

两个基座均需单独获取。上表中的 revision 标识已核验的下载来源。MoLlama 适配器记录 `revision: null`，Uni-Mol2 推理包记录基座哈希。两者均未记录训练时的 Git revision。

从 [MoLlama](https://huggingface.co/acharkq/MoLlama/tree/0d2611cf87e9a046d8e97411ea48416270ccd3df) 和 [Uni-Mol2](https://huggingface.co/dptech/Uni-Mol2/tree/bf37d253c0f5ac61f468137eb00059978a104ff0) 固定快照获取基座，并按 `model_sources.json` 核对文件哈希。

使用已核验的 MoLlama 基座快照推理时，将其目录作为 `model_name`、恢复的适配器目录作为 `adapter_path`，传给 `pool_bo.mollama.load_model_and_tokenizer`。

## 许可与分发

根目录 PolyForm Noncommercial 1.0.0 许可证适用于本项目原创源码，不替代第三方模型、tokenizer 或数据集的许可。

- [Uni-Mol2 官方模型仓库](https://huggingface.co/dptech/Uni-Mol2)标注 MIT。重新分发其权重时需保留[上游版权与许可](vendor/UNIMOL_LICENSE.txt)。
- 本项目使用 MoLlama 开展钙钛矿钝化剂筛选研究，并引用 NExT-Mol。2026-09-12 核查[模型仓库](https://huggingface.co/acharkq/MoLlama)和[代码仓库](https://github.com/acharkq/NExT-Mol)时未找到明确许可证。上游模型及衍生资产的再分发条款未明确。

学术使用和论文引用不构成上游权重的再分发授权。

## 引用

- Liu 等：**NExT-Mol: 3D Diffusion Meets 1D Language Modeling for 3D Molecule Generation**，ICLR 2025。[论文](https://openreview.net/forum?id=p66a00KLWN) · [作者仓库](https://github.com/acharkq/NExT-Mol)。
- Ji 等：**Uni-Mol2: Exploring Molecular Pretraining Model at Scale**，NeurIPS 2024。[论文](https://arxiv.org/abs/2406.14969) · [官方仓库](https://github.com/deepmodeling/Uni-Mol)。
