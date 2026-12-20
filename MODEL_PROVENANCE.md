# Model provenance

[中文](MODEL_PROVENANCE_CN.md) | [Project guide](README.md) | [Machine-readable manifest](model_sources.json)

## Distributed models

The [scientific dependencies](SCIENTIFIC_DEPENDENCIES.md) list external runtimes and the separately obtained AIMNet2 potential.

| Component | Upstream base | Project release | Distributed weights |
| --- | --- | --- | --- |
| MoLlama | `acharkq/MoLlama` | `mollama_v1` | LoRA adapter, configuration and tokenizer |
| Uni-Mol2 | `dptech/Uni-Mol2`, 84M | `unimol2_v1` | Trained 50-target regression head, inference metadata and split manifest |

The MoLlama adapter uses LoRA (rank 16, alpha 32, dropout 0.1) on the projections listed in `adapter_config.json`. Its recorded PEFT version is 0.19.1. The [training corpus](data/training/baseline_v1/README.md) contains 18,968 single-component cations. SELFIES encoding yielded 17,070 training sequences and 1,897 validation sequences.

Uni-Mol2 uses a frozen 84M backbone to extract 768-dimensional embeddings. The regression head predicts 50 scalar properties. Its evaluation uses a certified dataset of 23,767 fixed geometries. The training, validation and test sets contain 19,013, 2,377 and 2,377 molecules, respectively. Inference requires the backbone and `unimol_tools==0.1.6`. The loader verifies the backbone hash against the inference bundle.

## Fixed base files

| Base | Upstream revision | File | SHA-256 |
| --- | --- | --- | --- |
| MoLlama | `0d2611cf87e9a046d8e97411ea48416270ccd3df` | `model.safetensors` (1,939,548,640 bytes) | `683b7242aa7d655d0e9ccaa7faf80b72c798c8ebe453837c41c0b845073a92d1` |
| Uni-Mol2 84M | `bf37d253c0f5ac61f468137eb00059978a104ff0` | `modelzoo/84M/checkpoint.pt` (336,632,021 bytes) | `5b9241630f1cf0b173fb06d1e76096e5daf5f91c3e51b066ba69524dafe60e35` |

Obtain both base models separately. The revisions above identify verified download sources. The MoLlama adapter records `revision: null`. The Uni-Mol2 bundle records the backbone hash. Neither artifact records the training-time Git revision.

Download the [MoLlama](https://huggingface.co/acharkq/MoLlama/tree/0d2611cf87e9a046d8e97411ea48416270ccd3df) and [Uni-Mol2](https://huggingface.co/dptech/Uni-Mol2/tree/bf37d253c0f5ac61f468137eb00059978a104ff0) snapshots and verify their file hashes against `model_sources.json`.

For inference with the verified MoLlama base snapshot, pass its directory as `model_name` and the restored adapter directory as `adapter_path` to `pool_bo.mollama.load_model_and_tokenizer`.

## Licensing and redistribution

The root PolyForm Noncommercial 1.0.0 license covers this project's original source code. It does not replace third-party model, tokenizer or dataset terms.

- The [official Uni-Mol2 model repository](https://huggingface.co/dptech/Uni-Mol2) declares MIT. Preserve the [upstream copyright and license](vendor/UNIMOL_LICENSE.txt) when redistributing its weights.
- MoLlama is used for academic research on perovskite passivator screening with attribution to NExT-Mol. The review of the [model repository](https://huggingface.co/acharkq/MoLlama) and [source repository](https://github.com/acharkq/NExT-Mol) on 2026-09-12 found no explicit license. Redistribution terms for the upstream model and derived assets remain unspecified.

Research use and citation do not establish redistribution rights for upstream weights.

## References

- Liu et al. **NExT-Mol: 3D Diffusion Meets 1D Language Modeling for 3D Molecule Generation.** ICLR 2025. [Paper](https://openreview.net/forum?id=p66a00KLWN) · [Author repository](https://github.com/acharkq/NExT-Mol).
- Ji et al. **Uni-Mol2: Exploring Molecular Pretraining Model at Scale.** NeurIPS 2024. [Paper](https://arxiv.org/abs/2406.14969) · [Official repository](https://github.com/deepmodeling/Uni-Mol).
