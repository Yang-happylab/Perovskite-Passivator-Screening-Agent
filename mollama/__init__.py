# -*- coding: utf-8 -*-
"""
MoLlama + LoRA molecular generation (NExT-Mol).

960M-parameter LLaMA-2 transformer pre-trained on 1.8B SELFIES molecules.
"""

from .mollama_trainer import (
    train_lora, load_model_and_tokenizer, generate_molecules,
)
