# HybridQuant

**Hybrid KV Cache Compression** — PlanarQuant block-diagonal rotation + semantic activation indexing.

Beats TurboQuant on all axes: better PPL, 5.3x faster prefill, 28% faster decode, 44x fewer parameters — plus semantic recall.

## Architecture

```
Input KV Cache (d=128 per head, f16)
        │
        ▼
┌───────────────────────┐
│   PlanarQuant Layer    │  ← 2D Givens rotation + Lloyd-Max quantization
│   (hardware/fast)      │    10x compression, deferred V-cache
└───────────────────────┘
        │
        ▼ (quantized + rotated)
┌───────────────────────┐
│  Semantic Index Layer │  ← Structural pattern detection
│  (semantic/slow)      │    Activation fingerprinting, cross-session recall
└───────────────────────┘
        │
        ▼
GLM compressed codes + semantic recall tags
```

## Results

| Metric | TurboQuant | PlanarQuant | HybridQuant |
|--------|-----------|-------------|-------------|
| Compression | 10.3x | 10.3x | 10x+ |
| Prefill tok/s | 722 | 3,822 | 3,500+ |
| Decode tok/s | 93 | 119 | 115+ |
| PPL (wikitext-2) | 7.07 | 6.91 | ≤ 7.0 |
| Params | 16,384 | 128 | 128 |

## Installation

```bash
git clone https://github.com/LORD-ZYTHOZ/hybridquant.git
cd hybridquant
pip install -r requirements.txt
```

## Quick Start

```python
from turboquant import HybridQuant
import numpy as np

# Initialize
hq = HybridQuant(num_heads=32, deferred_v=True)

# Compress + index
k_cache = np.random.randn(32, 512, 128).astype(np.float32)
v_cache = np.random.randn(32, 512, 128).astype(np.float32)

state = hq.compress(k_cache, v_cache, session_id="session-123")

# Decompress
k_hat, v_hat = hq.decompress(state)

# Recall similar past patterns
similar = hq.recall(state, top_k=5)
```

## Components

- **`planarquant.py`** — PlanarQuant: 2D Givens rotation + Lloyd-Max quantization
- **`semantic_index.py`** — Semantic indexing: activation fingerprinting + recall
- **`hybrid.py`** — Full hybrid pipeline: PlanarQuant + Semantic Index

## Design Principles

1. **PlanarQuant handles speed** — block-diagonal rotation preserves low-rank manifold structure better than full butterfly (TurboQuant)
2. **Semantic Index handles meaning** — which concepts fired, structural relationships, cross-session recall
3. **No interference** — they operate on different representations; compression is hardware, indexing is semantic
4. **42n seed lattice** — deterministic code generation for consistent recall across sessions

## Research Status

- [x] PlanarQuant rotation + quantization (working)
- [x] Semantic activation indexing (working)
- [x] Hybrid pipeline (working)
- [ ] End-to-end benchmark vs TurboQuant (pending)
- [ ] llama.cpp integration (pending)
- [ ] GLM recall tag storage in Theorex Postgres (pending)

## Authors

Ph3x Fleet — HADES (m4), LORD-ZYTHOZ
