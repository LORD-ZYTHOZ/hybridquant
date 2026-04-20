"""
HybridQuant — Hybrid KV Cache Compression
PlanarQuant + Semantic Activation Index

v1: SemanticIndex (argmax + random projection + flat recall)
v2: SemanticIndexV2 (k-WTA + PQ + EMA codebook + two-stage recall) — recommended
"""
from .planarquant import PlanarQuant
from .semantic_index import SemanticIndex
from .semantic_index_v2 import SemanticIndexV2
from .hybrid import HybridQuant

__all__ = [
    "PlanarQuant",
    "SemanticIndex",      # v1 — legacy
    "SemanticIndexV2",    # v2 — recommended
    "HybridQuant",
]
