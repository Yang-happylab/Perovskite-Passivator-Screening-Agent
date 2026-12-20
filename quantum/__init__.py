# -*- coding: utf-8 -*-
"""
Quantum chemistry descriptors via xTB GFN2 + Multiwfn wavefunction analysis.
"""
import os


def atom_refs_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "atom_refs")
