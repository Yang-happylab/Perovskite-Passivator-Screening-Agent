---
base_model: acharkq/MoLlama
library_name: peft
pipeline_tag: text-generation
tags:
- base_model:adapter:acharkq/MoLlama
- lora
- transformers
---

# MoLlama adapter for perovskite passivators

This LoRA adapter generates candidate organic cations for perovskite passivation. It uses the `acharkq/MoLlama` base model with rank 16, alpha 32 and dropout 0.1. The base model is obtained separately.

The v1 structure certification supplied 18,968 single-component structures. One failed SELFIES encoding. Training used 17,070 sequences and validation used 1,897. The lowest validation loss was 0.68235 at step 1,400. The corpus SHA-256 is `aced34f095885a3a330fb1a4695d17fe8b4e8c09f8bea9b08520228a56dd7bfb`.

The upstream model repository leaves redistribution terms for the base model and derived assets unspecified. The project source license covers original project code.

## 钙钛矿钝化剂 MoLlama 适配器

该 LoRA 适配器用于生成钙钛矿钝化剂候选有机阳离子。基座模型为 `acharkq/MoLlama`，需单独获取。适配器的秩为 16，alpha 为 32，dropout 为 0.1。

v1 结构认证批次 提供了 18,968 个单组分结构，其中 1 个未通过 SELFIES 编码。训练集和验证集分别包含 17,070 和 1,897 条序列。第 1,400 步的验证损失最低，为 0.68235。语料的 SHA-256 为 `aced34f095885a3a330fb1a4695d17fe8b4e8c09f8bea9b08520228a56dd7bfb`。

上游模型仓库未明确基座模型及衍生资产的再分发条款。项目源码许可适用于本项目的原创代码。
