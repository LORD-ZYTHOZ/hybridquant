#!/usr/bin/env python3
"""
Semantic Index v2 - Multi-Scale Hash with k-WTA + PQ + Temporal Smoothing

Improvements over v1:
- k-WTA (k=3) instead of argmax: captures broader semantic neighborhood
- Product Quantization (PQ): split 128d into 4×32d sub-vectors for fine-grained matching
- Temporal smoothing: 4-token sliding window before fingerprinting
- Two-stage recall: Tier 1 coarse code match → Tier 2 cosine rerank on PQ codes
- Adaptive EMA codebook: lattice points drift toward actual activation manifold
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import json
import hashlib

# 42n seed - deterministic init for reproducibility
SEED = 42
rng = np.random.default_rng(SEED)

# k-WTA sparsity parameter
K_WTA = 3


class EMACodebook:
    """
    Exponential Moving Average codebook - adaptive centroid tracking.

    Replaces the static 42n lattice with learnable centroids that drift
    toward the densest activation regions during inference.
    """

    def __init__(self, n_codes: int, d: int, decay: float = 0.99):
        """
        Args:
            n_codes: Number of codebook entries
            d: Code dimension
            decay: EMA decay (higher = slower adaptation)
        """
        self.n_codes = n_codes
        self.d = d
        self.decay = decay

        # Initialize centroids with k-means on random data (seeded)
        self.centroids = self._init_centroids(n_codes, d)

        # EMA counters (for moving average update)
        self.counts = np.ones(n_codes, dtype=np.float32)

    def _init_centroids(self, n: int, d: int) -> np.ndarray:
        """K-means init with seeded RNG."""
        # Random init
        centroids = rng.standard_normal((n, d)).astype(np.float32)
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)

        # A few k-means iterations for better init
        for _ in range(10):
            # Assign to nearest
            sim = centroids @ centroids.T
            np.fill_diagonal(sim, -np.inf)
            assign = np.argmax(sim, axis=1)

            # Update
            new_centroids = np.zeros_like(centroids)
            for i in range(n):
                mask = assign == i
                if mask.any():
                    new_centroids[i] = centroids[mask].mean(axis=0)
                else:
                    new_centroids[i] = centroids[i]

            new_centroids /= np.linalg.norm(new_centroids, axis=1, keepdims=True) + 1e-8
            centroids = new_centroids

        return centroids

    def update(self, assignments: np.ndarray, vectors: np.ndarray):
        """
        Update centroids via EMA based on assignments.

        Called after each inference pass with the vectors that were assigned.
        """
        for code_id in range(self.n_codes):
            mask = assignments == code_id
            if not mask.any():
                continue

            assigned_vectors = vectors[mask]

            # EMA update: new = decay * old + (1-decay) * new_mean
            new_mean = assigned_vectors.mean(axis=0)
            self.centroids[code_id] = (
                self.decay * self.centroids[code_id] +
                (1 - self.decay) * new_mean
            )
            # Re-normalize
            self.centroids[code_id] /= (np.linalg.norm(self.centroids[code_id]) + 1e-8)

            # Update count
            self.counts[code_id] = (
                self.decay * self.counts[code_id] + (1 - self.decay) * mask.sum()
            )

    def assign(self, vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assign vectors to nearest centroids.

        Returns:
            codes: (batch,) assigned code indices
            distances: (batch,) distances to assigned centroids
        """
        # Cosine similarity: both normalized so dot = cos sim
        sim = vectors @ self.centroids.T  # (batch, n_codes)
        codes = np.argmax(sim, axis=1).astype(np.uint16)
        best_sim = sim[np.arange(len(vectors)), codes]
        distances = 1 - best_sim  # Convert similarity to distance
        return codes, distances


class SemanticIndexV2:
    """
    Multi-Scale Hash semantic index.

    Architecture (v2):
    1. Temporal smoothing: 4-token sliding window
    2. k-WTA sparsity: k=3 sparse hash per sub-vector
    3. Product Quantization: 128d → 4×32d sub-projections
    4. EMA adaptive codebook: drifting centroids vs static lattice
    5. Two-stage recall: coarse code → cosine rerank
    """

    def __init__(self, d: int = 128, n_codes: int = 256,
                 k_wta: int = K_WTA, smoothing_window: int = 4,
                 n_subvectors: int = 4):
        """
        Args:
            d: Activation dimension
            n_codes: Number of coarse codes
            k_wta: k for k-WTA sparsity
            smoothing_window: Tokens to average before fingerprinting
            n_subvectors: Number of PQ sub-vectors
        """
        self.d = d
        self.n_codes = n_codes
        self.k_wta = k_wta
        self.smoothing_window = smoothing_window
        self.n_subvectors = n_subvectors
        self.sub_d = d // n_subvectors

        # Sub-vector projection matrices (PQ)
        self.sub_projections = [
            rng.standard_normal((self.sub_d, n_codes // n_subvectors)).astype(np.float32)
            for _ in range(n_subvectors)
        ]
        for p in self.sub_projections:
            p /= np.linalg.norm(p, axis=0)

        # EMA codebook for coarse codes
        self.codebook = EMACodebook(n_codes, d, decay=0.99)

        # Sequence buffer for temporal smoothing
        self._seq_buffer = {}

    def _temporal_smooth(self, rotated_kv: np.ndarray,
                         seq_idx: np.ndarray) -> np.ndarray:
        """
        Apply temporal smoothing via sliding window EMA.

        Args:
            rotated_kv: (batch, d) activation vectors
            seq_idx: (batch,) sequence indices for per-sequence smoothing

        Returns:
            Smoothed vectors (batch, d)
        """
        if self.smoothing_window <= 1:
            return rotated_kv

        smoothed = np.zeros_like(rotated_kv)

        for i in range(len(rotated_kv)):
            seq = int(seq_idx[i]) if seq_idx is not None else 0

            if seq not in self._seq_buffer:
                self._seq_buffer[seq] = []

            self._seq_buffer[seq].append(rotated_kv[i])

            # Keep only recent window
            if len(self._seq_buffer[seq]) > self.smoothing_window:
                self._seq_buffer[seq].pop(0)

            # EMA across window
            window = np.array(self._seq_buffer[seq])
            smoothed[i] = np.convolve(
                window[:, 0],  # just first dim for scalar weights
                np.ones(self.smoothing_window) / self.smoothing_window,
                mode='same'
            )[self.smoothing_window // 2]

            # Full vector: weighted average
            weights = np.exp(-np.arange(len(window)) * 0.3)[::-1]
            weights /= weights.sum()
            smoothed[i] = np.average(window, axis=0, weights=weights)

        return smoothed

    def _k_wta(self, fingerprint: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        k-Winner-Takes-All: keep top-k activations, zero rest.

        Returns:
            k_hot: (batch, n_codes) sparse k-hot vectors
            k_indices: (batch, k) indices of winners
        """
        batch = fingerprint.shape[0]
        k_hot = np.zeros_like(fingerprint)
        k_indices = np.zeros((batch, self.k_wta), dtype=np.int32)

        for i in range(batch):
            # Top-k indices
            top_k_idx = np.argpartition(fingerprint[i], -self.k_wta)[-self.k_wta:]
            top_k_idx = top_k_idx[np.argsort(fingerprint[i][top_k_idx])[::-1]]
            k_indices[i] = top_k_idx
            k_hot[i, top_k_idx] = fingerprint[i, top_k_idx]

        return k_hot, k_indices

    def _pq_encode(self, vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Product Quantization: split into sub-vectors, encode each.

        Returns:
            pq_codes: (batch, n_subvectors) PQ code indices
            sub_fingerprints: (batch, n_subvectors, n_codes_sub) raw sub-projection outputs
        """
        batch = vectors.shape[0]
        n_sub = self.n_codes // self.n_subvectors

        pq_codes = np.zeros((batch, self.n_subvectors), dtype=np.uint8)
        sub_fingerprints = np.zeros((batch, self.n_subvectors, n_sub), dtype=np.float32)

        for sub_idx in range(self.n_subvectors):
            start = sub_idx * self.sub_d
            end = start + self.sub_d
            sub_vecs = vectors[:, start:end]  # (batch, sub_d)

            # Project
            sub_fp = sub_vecs @ self.sub_projections[sub_idx]
            sub_fingerprints[:, sub_idx] = sub_fp

            # k-WTA on sub-vector
            k_hot, _ = self._k_wta(sub_fp)

            # Code: argmax of k-hot (winners compete)
            winners = np.where(k_hot != 0)
            # For each sample, pick the winner with highest activation
            codes = np.argmax(k_hot, axis=1).astype(np.uint8)
            pq_codes[:, sub_idx] = codes

        return pq_codes, sub_fingerprints

    def extract_features(self, rotated_kv: np.ndarray,
                        seq_idx: Optional[np.ndarray] = None
                        ) -> Dict[str, np.ndarray]:
        """
        Extract semantic features from rotated KV activation block.

        Args:
            rotated_kv: (batch, d) rotated activation
            seq_idx: (batch,) sequence indices for temporal smoothing

        Returns:
            Feature dict
        """
        if rotated_kv.ndim == 1:
            rotated_kv = rotated_kv[np.newaxis, ...]
            if seq_idx is not None:
                seq_idx = seq_idx[np.newaxis, ...]

        # 1. Temporal smoothing
        smoothed = self._temporal_smooth(rotated_kv, seq_idx)

        # 2. Coarse fingerprint via EMA codebook
        coarse_codes, coarse_dist = self.codebook.assign(smoothed)

        # 3. PQ encoding for fine-grained similarity
        pq_codes, sub_fps = self.pq_encode(smoothed)

        # 4. k-WTA on PQ fingerprint (flattened sub-fingerprints)
        # PQ fingerprint: (batch, n_subvectors, n_sub_codes) → (batch, n_codes)
        batch_size = sub_fps.shape[0]
        n_sub_codes = sub_fps.shape[2]
        full_fp = sub_fps.reshape(batch_size, -1)  # (batch, n_subvectors * n_sub_codes)
        k_hot, k_indices = self._k_wta(full_fp)

        return {
            "smoothed": smoothed,
            "coarse_codes": coarse_codes,
            "coarse_dist": coarse_dist,
            "pq_codes": pq_codes,
            "sub_fingerprints": sub_fps,
            "k_hot": k_hot,
            "k_indices": k_indices,
            "norms": np.linalg.norm(smoothed, axis=1)
        }

    def pq_encode(self, vectors: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Public PQ encode."""
        return self._pq_encode(vectors)

    def assign_codes(self, features: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assign semantic codes using two-stage approach.

        Tier 1: EMA codebook (coarse, O(1))
        Tier 2: k-WTA code from PQ winners

        Returns:
            codes: (batch,) semantic code indices
            confidence: (batch,) assignment confidence
        """
        coarse_codes = features["coarse_codes"]
        coarse_dist = features["coarse_dist"]

        # Confidence from distance to centroid
        confidence = 1.0 / (1.0 + coarse_dist)

        return coarse_codes.astype(np.uint16), confidence

    def _safe_slice(self, arr: np.ndarray) -> np.ndarray:
        """Slice array to first element, handling scalars."""
        if arr.ndim == 0:
            return arr
        return arr[0]

    def build_recall_tag(self, codes: np.ndarray,
                         features: Dict[str, np.ndarray],
                         session_id: str) -> Dict[str, Any]:
        """Build recall tag with multi-scale hash."""
        code = int(self._safe_slice(codes))
        k_hot = self._safe_slice(features["k_hot"])
        pq_codes = self._safe_slice(features["pq_codes"])
        k_indices = self._safe_slice(features["k_indices"])
        coarse_dist = self._safe_slice(features["coarse_dist"])

        # Multi-scale hash: coarse code + PQ codes + k-WTA indices
        hash_input = f"{session_id}:{code}:{tuple(pq_codes.tolist())}:{SEED}"
        tag_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]

        return {
            "code": code,
            "pq_codes": pq_codes.tolist(),
            "k_indices": k_indices.tolist(),
            "fingerprint": k_hot.tolist(),
            "tag_hash": tag_hash,
            "coarse_dist": float(coarse_dist),
            "session": session_id
        }

    def index_batch(self, rotated_kv: np.ndarray,
                    seq_idx: Optional[np.ndarray] = None,
                    session_id: str = "default"
                    ) -> Tuple[np.ndarray, List[Dict]]:
        """
        Full indexing pipeline with temporal smoothing.
        """
        features = self.extract_features(rotated_kv, seq_idx)
        codes, confidence = self.assign_codes(features)

        recall_tags = []
        for i in range(codes.shape[0]):
            single_features = {k: v[i:i+1] if v.ndim > 1 else v[i] for k, v in features.items()}
            tag = self.build_recall_tag(codes[i:i+1], single_features, session_id)
            tag["confidence"] = float(confidence[i]) if confidence.shape[0] > i else 0.5
            recall_tags.append(tag)

        # Update EMA codebook with assigned vectors
        self.codebook.update(codes, features["smoothed"])

        return codes, recall_tags

    def two_stage_recall(self, query_tag: Dict,
                         recall_tags: List[Dict],
                         top_k: int = 5) -> List[Dict]:
        """
        Two-stage recall: Tier 1 exact code match → Tier 2 cosine rerank.

        Tier 1: Exact coarse code match (fast filter)
        Tier 2: Cosine similarity on sub-fingerprints (fine ranking)
        """
        if not recall_tags:
            return []

        # Tier 1: candidates with same coarse code
        query_code = query_tag.get("code", -1)
        candidates = [t for t in recall_tags if t.get("code") == query_code]

        if not candidates:
            # Fall back to all tags, sorted by code proximity
            all_codes = np.array([t.get("code", 0) for t in recall_tags])
            code_dist = np.abs(all_codes - query_code)
            nearby = np.argsort(code_dist)[:top_k * 2]
            candidates = [recall_tags[i] for i in nearby]

        # Tier 2: cosine rerank on k-hot fingerprints
        query_fp = np.array(query_tag.get("fingerprint", []))
        query_pq = np.array(query_tag.get("pq_codes", []))

        scored = []
        for tag in candidates:
            tag_fp = np.array(tag.get("fingerprint", []))
            tag_pq = np.array(tag.get("pq_codes", []))

            if len(query_fp) == 0 or len(tag_fp) == 0:
                continue

            # k-WTA IoU: how many k-winners overlap
            query_k = set(tag.get("k_indices", []))
            tag_k = set(tag.get("k_indices", []))
            intersection = len(query_k & tag_k)
            union = len(query_k | tag_k)
            k_iou = intersection / (union + 1e-8)

            # Cosine on k-hot
            cos_sim = np.dot(query_fp, tag_fp) / (
                np.linalg.norm(query_fp) * np.linalg.norm(tag_fp) + 1e-8
            )

            # PQ sub-code match rate
            pq_match = np.mean(query_pq == tag_pq)

            # Combined score
            score = 0.4 * k_iou + 0.4 * cos_sim + 0.2 * pq_match
            scored.append((score, tag))

        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, tag in scored[:top_k]:
            t = tag.copy()
            t["recall_score"] = float(score)
            t["k_iou"] = k_iou
            t["cosine"] = float(cos_sim)
            t["pq_match"] = float(pq_match)
            results.append(t)

        return results

    def clear_buffer(self):
        """Clear temporal smoothing buffer (call between sessions)."""
        self._seq_buffer.clear()


def test():
    """Test SemanticIndexV2."""
    d = 128
    n_codes = 256

    si = SemanticIndexV2(d=d, n_codes=n_codes, k_wta=3, smoothing_window=4)

    np.random.seed(42)
    batch = 8
    seq_len = 16
    rotated_kv = rng.standard_normal((batch, d)).astype(np.float32)
    seq_idx = np.arange(batch) % seq_len

    # Index
    codes, tags = si.index_batch(rotated_kv, seq_idx, session_id="test-session")

    print(f"=== SemanticIndexV2 Test ===")
    print(f"Batch: {batch}")
    print(f"Unique codes: {len(np.unique(codes))}")
    print(f"Code distribution: min={codes.min()}, max={codes.max()}")
    print(f"First tag - code={tags[0]['code']}, hash={tags[0]['tag_hash'][:8]}")

    # Two-stage recall test
    if len(tags) > 1:
        # Index more from different session to test cross-session recall
        si2 = SemanticIndexV2(d=d, n_codes=n_codes)
        codes2, tags2 = si2.index_batch(
            rng.standard_normal((batch, d)).astype(np.float32) * 0.5 + rotated_kv * 0.5,
            seq_idx, session_id="session-2"
        )

        all_tags = tags + tags2
        recall = si.two_stage_recall(tags[0], all_tags, top_k=3)
        print(f"Two-stage recall: {len(recall)} results")
        for r in recall:
            print(f"  score={r.get('recall_score', 0):.3f} code={r['code']} session={r['session']}")

    # k-WTA test
    print(f"k-WTA: k={si.k_wta}, sub_vectors={si.n_subvectors}, sub_d={si.sub_d}")

    return codes, tags


if __name__ == "__main__":
    test()

