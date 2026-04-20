# HybridQuant — Architecture Spec v2

## Overview

HybridQuant combines two complementary KV cache compression techniques:

1. **PlanarQuant** (from RotorQuant) — block-diagonal Givens rotation + Lloyd-Max scalar quantization. Handles the *hardware layer*: fast prefill, 10x compression, minimal PPL degradation.
2. **Semantic Activation Index v2** (our contribution) — Multi-Scale Hash with k-WTA + Product Quantization + EMA codebook + temporal smoothing. Handles the *semantic layer*: which patterns fired, cross-session recall, concept relationships.

## Architecture

```
Input KV Cache (d=128 per head, f16)
        │
        ▼
┌───────────────────────┐
│   PlanarQuant Layer    │  ← Block-diagonal rotation (Givens 2D)
│   (hardware/fast)      │    - 2D Givens rotations per pair
│                        │    - Lloyd-Max scalar quantization
│   Compression: 10x    │    - Deferred V-cache (f16 prefill)
└───────────────────────┘
        │
        ▼ (quantized + rotated KV blocks)
┌─────────────────────────────────────────┐
│  Semantic Index v2 (Multi-Scale Hash)    │
│  (semantic/slow)                        │
│                                         │
│  1. Temporal smoothing (4-token window) │
│  2. EMA adaptive codebook (coarse codes) │
│  3. Product Quantization (4×32d sub)    │
│  4. k-WTA sparsity (k=3, sparse hash)   │
│  5. Two-stage recall (exact→cosine)      │
└─────────────────────────────────────────┘
        │
        ▼
GLM compressed codes + semantic recall tags → Theorex Postgres
```

## Key Improvements over v1

| Component | v1 (old) | v2 (new) | Why |
|-----------|----------|----------|-----|
| Code assignment | argmax(random_proj) | EMA codebook + PQ | Learned centroids track actual activation manifold |
| Fingerprint | flat 256-d random projection | PQ 4×64d sub-vectors | Fine-grained partial matching |
| Sparsity | 1-hot (argmax) | k-hot (k=3) | Brittle → robust overlap |
| Recall | 1-stage (exact only) | 2-stage (exact → cosine rerank) | Exact match too strict; cosine recovers near-misses |
| Temporal | none | 4-token sliding window | Single tokens are noisy; chunks are stable |
| Lattice | static 42n seed | EMA adaptive centroids | Static wastes capacity; EMA follows the manifold |

## PlanarQuant (Hardware Layer)

### Rotation Basis
- **Method:** 2D Givens rotations (PlanarQuant) — block-diagonal, fully parallelizable
- **Why:** Real attention vectors live on low-rank manifolds; full d×d butterfly (TurboQuant) over-scrambles
- **Params:** 128 per head (vs TurboQuant's 16,384)
- **FMAs:** 256 per rotation (vs 16,384 for butterfly)

### Quantization
- **Type:** Symmetric 3-bit Lloyd-Max (iso3) or 4-bit (iso4)
- **K-cache:** Always quantized (maximum compression)
- **V-cache:** iso3 for quality, f16 for zero PPL loss (configurable)
- **Deferred:** V-cache stays f16 during prefill, quantized post

### Performance Targets
| Metric | TurboQuant | PlanarQuant | HybridQuant v2 |
|--------|-----------|-------------|----------------|
| Compression | 10.3x | 10.3x | 10x+ |
| Prefill tok/s | 722 | 3,822 | 3,500+ |
| Decode tok/s | 93 | 119 | 115+ |
| PPL (wikitext-2) | 7.07 | 6.91 | ≤ 7.0 |

## Semantic Index v2 (Semantic Layer)

### Tier 1 — Coarse Code (O(1) lookup)
- **EMA Adaptive Codebook:** 256 centroids that drift toward densest activation regions
- **Assignment:** cosine similarity to nearest centroid
- **Update:** EMA after each batch (decay=0.99)

### Tier 2 — Fine Ranking (PQ + k-WTA)
- **Product Quantization:** 128d → 4×32d sub-vectors, each projected to 64-d subspace
- **k-WTA:** top-3 activations kept, rest zeroed — creates sparse overlapping hashes
- **Recall:** k-WTA IoU + cosine similarity on sparse hashes

### Two-Stage Recall Pipeline
```
Query tag
    │
    ▼
Tier 1: Exact coarse code match → candidate set
    │
    ▼
Tier 2: Cosine similarity on k-hot fingerprints
        + PQ sub-code match rate
        + k-WTA IoU
    │
    ▼
Ranked top-k results
```

### Temporal Smoothing
- Sliding window EMA (window=4 tokens) before fingerprinting
- Reduces single-token noise
- Chunks represent stable concepts, not partial syntax

## Blend Strategy

### When to Use Each Layer

| Scenario | Layer Used |
|----------|-----------|
| Prompt processing (prefill) | PlanarQuant only (semantic index deferred) |
| Short context (< 512 tokens) | PlanarQuant only (no semantic gain yet) |
| Long context (> 512 tokens) | Hybrid v2: PlanarQuant + SemanticIndexV2 |
| Cross-session recall | SemanticIndexV2 only |
| Real-time inference | PlanarQuant only |

## File Structure

```
hybridquant/
├── SPEC.md (this file)
├── README.md
├── requirements.txt
├── turboquant/
│   ├── __init__.py
│   ├── planarquant.py       # PlanarQuant (2D Givens) — our optimized version
│   ├── semantic_index.py     # v1 — legacy
│   ├── semantic_index_v2.py  # v2 — recommended (k-WTA + PQ + EMA + temporal)
│   ├── hybrid.py             # Blend: PlanarQuant + SemanticIndex
│   └── utils.py
└── tests/
    ├── test_planarquant.py
    └── test_semantic_index.py
```

## Research Questions (resolved)

- [x] Is argmax fingerprinting right? **No** — replaced with k-WTA (k=3)
- [x] Is flat random projection right? **No** — replaced with PQ (4×32d)
- [x] Is static 42n seed right? **No** — replaced with EMA adaptive codebook
- [x] Is 1-stage recall right? **No** — replaced with 2-stage (exact → cosine)
- [x] Is rotated vs raw correct? **Rotated** — confirmed correct
- [x] How to improve recall hit rate? **k-WTA overlap + two-stage cosine rerank**

## Research Questions (remaining)

- [ ] End-to-end benchmark vs TurboQuant (PPL on wikitext-2)
- [ ] llama.cpp integration for actual deployment
- [ ] GLM recall tag storage in Theorex Postgres
- [ ] Optimal k for k-WTA (currently k=3, needs empirical validation)
- [ ] Optimal EMA decay (currently 0.99, needs tuning)

## Authors

Ph3x Fleet — HADES (m4), LORD-ZYTHOZ
Nova (strategy review)
qwen-sage (architectural analysis)
