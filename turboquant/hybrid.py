#!/usr/bin/env python3
"""
HybridQuant — PlanarQuant + Semantic Index
Best of both: 10x compression (PlanarQuant) + semantic recall (our addition).
"""
import numpy as np
from typing import Dict, Tuple, Optional, List, Any
try:
    from .planarquant import PlanarQuant
    from .semantic_index import SemanticIndex
except ImportError:
    from turboquant.planarquant import PlanarQuant
    from turboquant.semantic_index import SemanticIndex

DEFAULT_SESSION = "hybridquant-default"


class HybridQuant:
    """
    Hybrid KV cache compression pipeline.
    
    Layer 1: PlanarQuant (hardware) — fast rotation + quantization
    Layer 2: Semantic Index (semantic) — structural pattern detection + recall
    
    Usage:
        hq = HybridQuant(num_heads=32, deferred_v=True)
        
        # Compress + index
        state = hq.compress(k_cache, v_cache, session_id="session-123")
        
        # Decompress
        k_hat, v_hat = hq.decompress(state)
        
        # Recall similar past patterns
        similar = hq.recall(state)
    """
    
    def __init__(self, num_heads: int = 32, d: int = 128,
                 bits: int = 3, deferred_v: bool = True,
                 n_semantic_codes: int = 256):
        self.num_heads = num_heads
        self.d = d
        
        # Layer 1: PlanarQuant
        self.planar = PlanarQuant(bits=bits, deferred_v=deferred_v)
        
        # Layer 2: Semantic Index
        self.semantic = SemanticIndex(d=d, n_codes=n_semantic_codes)
        
        # Session history for recall
        self.recall_tags: List[Dict[str, Any]] = []
        self.session_id = DEFAULT_SESSION
    
    def compress(self, k_cache: np.ndarray, v_cache: np.ndarray,
                 thetas: Optional[np.ndarray] = None,
                 session_id: Optional[str] = None) -> Dict[str, Any]:
        """
        Full compression + semantic indexing pipeline.
        
        Args:
            k_cache: (num_heads, seq_len, d) Key cache
            v_cache: (num_heads, seq_len, d) Value cache
            thetas: optional rotation angles (generated if None)
            session_id: optional session ID for recall tags
        
        Returns:
            Compressed state dict (includes semantic codes + recall tags)
        """
        self.session_id = session_id or self.session_id
        
        # Layer 1: PlanarQuant compression
        pq_state = self.planar.compress_kv(k_cache, v_cache, thetas)
        
        # Layer 2: Semantic indexing on rotated activations
        # Index K and V separately (different semantics)
        batch_size = self.num_heads * k_cache.shape[1]
        
        # Flatten for semantic indexing: (batch, d)
        k_rotated_flat = pq_state["k_rotated"].reshape(batch_size, self.d)
        v_rotated_flat = pq_state["v_rotated"].reshape(batch_size, self.d)
        
        k_codes, k_tags = self.semantic.index_batch(k_rotated_flat, self.session_id)
        v_codes, v_tags = self.semantic.index_batch(v_rotated_flat, self.session_id)
        
        # Reshape codes back to (num_heads, seq_len)
        seq_len = k_cache.shape[1]
        k_codes = k_codes.reshape(self.num_heads, seq_len)
        v_codes = v_codes.reshape(self.num_heads, seq_len)
        
        # Store recall tags
        self.recall_tags.extend(k_tags)
        self.recall_tags.extend(v_tags)
        
        return {
            # PlanarQuant state
            "k_indices": pq_state["k_indices"],
            "k_residuals": pq_state["k_residuals"],
            "k_norms": pq_state["k_norms"],
            "v_indices": pq_state["v_indices"],
            "v_residuals": pq_state["v_residuals"],
            "v_norms": pq_state["v_norms"],
            "thetas": pq_state["thetas"],
            "deferred_v": pq_state["deferred_v"],
            
            # Semantic codes
            "k_codes": k_codes,
            "v_codes": v_codes,
            
            # For recall
            "session_id": self.session_id,
            "num_heads": self.num_heads,
            "seq_len": seq_len,
            "d": self.d,
        }
    
    def decompress(self, state: Dict[str, Any]
                  ) -> Tuple[np.ndarray, np.ndarray]:
        """Decompress to KV cache."""
        # Layer 1: PlanarQuant decompression
        k_hat, v_hat = self.planar.decompress_kv(state)
        return k_hat, v_hat
    
    def recall(self, state: Dict[str, Any],
               top_k: int = 5) -> Dict[str, List[Dict]]:
        """
        Recall similar past patterns from semantic index.
        
        Returns:
            Dict with 'k_recall' and 'v_recall' lists of similar past patterns
        """
        # Get current fingerprints from codes
        k_codes = state["k_codes"]
        v_codes = state["v_codes"]
        
        seq_len = state["seq_len"]
        num_heads = state["num_heads"]
        
        k_recall = []
        v_recall = []
        
        for h in range(num_heads):
            for s in range(seq_len):
                # Find matching tag for this code
                k_code = k_codes[h, s]
                v_code = v_codes[h, s]
                
                # Search recall tags for this code
                k_similar = [t for t in self.recall_tags
                            if t["code"] == k_code and t.get("session") != state["session_id"]]
                v_similar = [t for t in self.recall_tags
                            if t["code"] == v_code and t.get("session") != state["session_id"]]
                
                k_recall.append(k_similar[:top_k])
                v_recall.append(v_similar[:top_k])
        
        return {"k_recall": k_recall, "v_recall": v_recall}
    
    def clear_history(self):
        """Clear recall history (call between unrelated sessions)."""
        self.recall_tags.clear()


def benchmark():
    """Benchmark HybridQuant vs PlanarQuant standalone."""
    import time
    
    num_heads = 32
    seq_len = 512
    d = 128
    
    np.random.seed(42)
    k_cache = np.random.randn(num_heads, seq_len, d).astype(np.float32)
    v_cache = np.random.randn(num_heads, seq_len, d).astype(np.float32)
    
    print("=== HybridQuant Benchmark ===")
    print(f"Shape: {num_heads} heads × {seq_len} seq × {d} dim")
    
    # PlanarQuant only
    print("\n--- PlanarQuant only ---")
    pq = PlanarQuant(bits=3, deferred_v=True)
    thetas = np.random.uniform(0, 2*np.pi, (num_heads, d//2)).astype(np.float32)
    
    t0 = time.perf_counter()
    pq_state = pq.compress_kv(k_cache, v_cache, thetas)
    pq_time = time.perf_counter() - t0
    
    k_hat, v_hat = pq.decompress_kv(pq_state)
    k_mse = np.mean((k_cache - k_hat)**2)
    v_mse = np.mean((v_cache - v_hat)**2)
    
    print(f"Time: {pq_time*1000:.2f}ms")
    print(f"K MSE: {k_mse:.6f}, V MSE: {v_mse:.6f}")
    
    # HybridQuant
    print("\n--- HybridQuant (PlanarQuant + Semantic Index) ---")
    hq = HybridQuant(num_heads=num_heads, deferred_v=True)
    
    t0 = time.perf_counter()
    hq_state = hq.compress(k_cache, v_cache, thetas, session_id="bench")
    hq_time = time.perf_counter() - t0
    
    k_hat2, v_hat2 = hq.decompress(hq_state)
    k_mse2 = np.mean((k_cache - k_hat2)**2)
    v_mse2 = np.mean((v_cache - v_hat2)**2)
    
    print(f"Time: {hq_time*1000:.2f}ms (+ {((hq_time-pq_time)/pq_time)*100:.1f}% vs PQ)")
    print(f"K MSE: {k_mse2:.6f}, V MSE: {v_mse2:.6f}")
    
    # Recall test
    t0 = time.perf_counter()
    recall = hq.recall(hq_state, top_k=3)
    recall_time = time.perf_counter() - t0
    print(f"Recall time: {recall_time*1000:.2f}ms")
    
    # Compression ratio
    orig_bytes = k_cache.nbytes + v_cache.nbytes
    comp_bytes = sum(v.nbytes for v in hq_state.values() if isinstance(v, np.ndarray))
    ratio = orig_bytes / comp_bytes
    print(f"Compression ratio: {ratio:.1f}x")


if __name__ == "__main__":
    benchmark()
