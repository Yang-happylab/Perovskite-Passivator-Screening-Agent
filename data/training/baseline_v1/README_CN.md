# 认证训练数据

[English](README.md) | [模型文件](../../../release/README_CN.md)

## 固定构象量子性质

v1 量子认证批次 将 23,767 个有机阳离子与其 XYZ 坐标及 ALPB(DMF) 溶剂模型下的 GFN2-xTB 单点性质逐一配对。每个阳离子的形式电荷为 +1。偶极矩取全原子几何中心为原点的总偶极矩模长，单位为 Debye。50 项标量任务中，22,440 个结构具有 N-H Wiberg 键级总和与均值。其余 1,327 个结构的这两项标签在训练中予以掩蔽。

状态归档将 SQLite 数据库、量子性质认证和任务定义恢复至 `data/state/fixed/`。量子签名为 `qf_d21c436ec4a8f6e683e656f5`。坐标归档将 23,767 个 XYZ 文件恢复至 `outputs/quantum/shared/structures/`，解压后共 43,523,744 字节。坐标以埃为单位。数据库记录了每个 XYZ 文件的 SHA-256。

## MoLlama 结构语料

`data/state/repair_certification/` 保存 v1 结构认证批次。18,969 个合格结构中，18,968 个结构为单一连通组分。相应语料及清单位于 `data/state/fixed/training/`。SELFIES 编码得到 18,967 条序列，其中训练集 17,070 条，验证集 1,897 条。

## 恢复

[清单](manifest.json) 记录两个归档、归档内各文件及器件桥接所用两份实验输入表的大小和 SHA-256。请使用全新检出的项目，在 Linux 或 WSL 中从包含 `pool_bo/` 的目录执行以下命令。

```bash
(
  set -e
  cd pool_bo/data/training/baseline_v1
  sha256sum -c - <<'SHA256'
0a2c81c6bd3253996d96d531771d647a1d03e9c9f4ab232384937199d0d1a444  training_state.tar.gz
a8e723913f9f206339d85b1bebe540b07201afb2d5e1754bed50b8132950f4ce  xyz_structures.tar.gz
SHA256
  tar --keep-old-files -xzf training_state.tar.gz -C ../../..
  tar --keep-old-files -xzf xyz_structures.tar.gz -C ../../..
)
```

解压时保留已有文件。随后按[模型文件说明](../../../release/README_CN.md)恢复校准参数、已训练模型和器件目标。
