# HybridQuant — Architecture Spec

## Overview

HybridQuant combines two complementary KV cache compression techniques:

1. **PlanarQuant** (from RotorQuant) — block-diagonal Givens rotation + Lloyd-Max scalar quantization. Handles the *hardware layer*: fast prefill, 10x compression, minimal PPL degradation.
2. **Semantic Activation Index** (our contribution) — structural pattern detection on rotated/quantized activations. Handles the *semantic layer*: which patterns fired, cross-session recall, concept relationships.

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
┌───────────────────────┐
│  Semantic Index Layer  │  ← Our addition
│  (semantic/slow)      │    - Structural pattern detection
│                        │    - Concept activation mapping
│   Memory: compressed   │    - Cross-session recall via GLM
│   codes                │    - 42n seed lattice (consistency)
└───────────────────────┘
        │
        ▼
Compressed Memory + Semantic Codes → GLM compressed representation
```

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
| Metric | TurboQuant | PlanarQuant | HybridQuant Target |
|--------|-----------|-------------|-------------------|
| Compression | 10.3x | 10.3x | 10x+ |
| Prefill tok/s | 722 | 3,822 | 3,500+ |
| Decode tok/s | 93 | 119 | 115+ |
| PPL (wikitext-2) | 7.07 | 6.91 | ≤ 7.0 |

## Semantic Index (Semantic Layer)

### Activation Pattern Detection
After PlanarQuant rotation + quantization, we analyze the **structural relationships** between activation blocks:

1. **Concept anchoring** — which semantic concepts are active in the current window
2. **Pattern mapping** — which rotation indices correspond to high-level reasoning steps
3. **Recall tags** — concepts that should persist across sessions

### Memory Integration
- Compressed semantic codes stored in Theorex Postgres (m1)
- GLM-4.7 (Sa'kan) receives: rotation indices + quantization centroids + semantic codes
- Recall: query semantic index → retrieve similar past patterns → inject as context

### 42n Seed Lattice
- Consistent mapping: same activation pattern → same semantic code (deterministic)
- Prevents "hallucinated recall" — if pattern doesn't match lattice, don't recall
- Enables fast approximate nearest-neighbor on compressed semantic space

## Blend Strategy

### When to Use Each Layer

| Scenario | Layer Used |
|----------|-----------|
| Prompt processing (prefill) | PlanarQuant only (semantic index deferred) |
| Short context (< 512 tokens) | PlanarQuant only (no semantic gain yet) |
| Long context (> 512 tokens) | Hybrid: PlanarQuant + Semantic Index |
| Cross-session recall | Semantic Index only |
| Real-time inference | PlanarQuant only |

### Why This Blend Works
- PlanarQuant handles what it's good at: raw compression speed
- Semantic Index handles what it can only do: meaning
- No interference: they operate on different representations
- The bottleneck is prefill; semantic indexing is post-process

## File Structure

```
hybridquant/
├── SPEC.md
├── README.md
├── requirements.txt
├── turboquant/              # Python reference implementation
│   ├── __init__.py
│   ├── planarquant.py       # PlanarQuant (2D Givens) — our optimized version
│   ├── semantic_index.py    # Our addition: semantic activation indexing
│   ├── hybrid.py            # Blend: PlanarQuant + Semantic Index
│   └── utils.py
├── cpp/                    # llama.cpp integration (future)
│   └── ...
└── tests/
    ├── test_planarquant.py
    └── test_semantic_index.py
```

## Research Questions

- [ ] Does semantic indexing on quantized activations degrade quality vs full precision?
- [ ] What's the optimal threshold for "long enough context" to trigger semantic index?
- [ ] Does 42n seed lattice improve recall precision vs naive semantic indexing?
- [ ] Can we train a lightweight adapter to predict which activation blocks are worth semantic indexing?

## Authors

Ph3x Fleet — HADES (m4), LORD-ZYTHOZ
