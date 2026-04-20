#!/usr/bin/env python3
"""
Semantic Index - Structural pattern detection on rotated/quantized KV activations.
Our unique contribution: bridges PlanarQuant's rotated activations to meaning.

Architecture:
  - Concept anchoring: detect which semantic concepts are active
  - Pattern mapping: map rotation indices to high-level reasoning steps
  - Recall tags: concepts that should persist across sessions
  - 42n seed lattice: deterministic code generation for consistent recall
"""
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
import json
import hashlib

# 42n seed - deterministic lattice for consistent code generation
SEED = 42
rng = np.random.default_rng(SEED)


class SemanticIndex:
    """
    Semantic indexing layer on top of PlanarQuant rotated activations.

    Takes rotated KV blocks (float32, after Givens rotation but before quantization)
    and extracts:
    1. Activation magnitude profile - which dimensions are dominant
    2. Pairwise ratios - structural relationships between dimensions
    3. Pattern fingerprint - compact hash of the activation structure
    """

    def __init__(self, d: int = 128, n_codes: int = 256):
        """
        Args:
            d: Activation dimension (must match PlanarQuant)
            n_codes: Number of semantic codes to generate
        """
        self.d = d
        self.n_codes = n_codes

        # Generate random projection matrix for fingerprinting
        # Not learned - deterministic via 42n seed
        self.projection = rng.standard_normal((d, n_codes)).astype(np.float32)
        self.projection /= np.linalg.norm(self.projection, axis=0)

        # Centroid anchors (k-means on random data - fixed seed)
        # These represent archetypal activation patterns
        self.anchors = self._generate_anchors(n_codes)

    def _generate_anchors(self, n: int) -> np.ndarray:
        """Generate n archetypal activation pattern anchors."""
        # Start with orthonormal basis + noise
        anchors = rng.standard_normal((n, self.d)).astype(np.float32)
        anchors /= np.linalg.norm(anchors, axis=1, keepdims=True)

        # Iterative k-means toward better coverage (fixed iterations)
        for _ in range(5):
            # Assign to nearest anchor
            similarities = anchors @ anchors.T
            np.fill_diagonal(similarities, -np.inf)
            assignments = np.argmax(similarities, axis=1)

            # Update anchors
            new_anchors = np.zeros_like(anchors)
            for i in range(n):
                mask = assignments == i
                if mask.any():
                    new_anchors[i] = anchors[mask].mean(axis=0)
                else:
                    new_anchors[i] = anchors[i]

            new_anchors /= np.linalg.norm(new_anchors, axis=1, keepdims=True) + 1e-8
            anchors = new_anchors

        return anchors

    def extract_features(self, rotated_kv: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Extract semantic features from rotated KV activation block.

        Args:
            rotated_kv: (d,) or (batch, d) rotated activation

        Returns:
            Feature dict with magnitude profile, ratios, fingerprint
        """
        if rotated_kv.ndim == 1:
            rotated_kv = rotated_kv[np.newaxis, ...]

        batch = rotated_kv.shape[0]

        # 1. Magnitude profile (normalized per vector)
        norms = np.linalg.norm(rotated_kv, axis=1, keepdims=True) + 1e-8
        magnitude = (rotated_kv ** 2) / (norms ** 2 + 1e-8)  # (batch, d), sums to ~1

        # 2. Pairwise ratios (d//2 values per vector)
        n_pairs = self.d // 2
        pairs = rotated_kv[:, :n_pairs*2].reshape(batch, n_pairs, 2)
        ratios = np.abs(pairs[:, :, 0] / (pairs[:, :, 1] + 1e-8))
        ratios = np.log1p(ratios)  # Log-scale for better scaling

        # 3. Fingerprint via random projection
        fingerprint = rotated_kv @ self.projection  # (batch, n_codes)
        fingerprint = np.tanh(fingerprint)  # Bound activations

        return {
            "magnitude": magnitude,      # (batch, d)
            "ratios": ratios,            # (batch, d//2)
            "fingerprint": fingerprint,  # (batch, n_codes)
            "norms": norms.squeeze(-1)   # (batch,)
        }

    def assign_codes(self, features: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        """
        Assign semantic codes based on features.

        Returns:
            codes: (batch,) semantic code indices
            confidence: (batch,) assignment confidence score
        """
        fingerprint = features["fingerprint"]

        # Code assignment: argmax of fingerprint activations
        # fingerprint: (batch, n_codes) — each dim represents activation of that code
        # higher activation = more similar to that semantic code
        codes = np.argmax(fingerprint, axis=1).astype(np.uint8)

        # Confidence: how much stronger the winner is vs second place
        sorted_fp = np.sort(fingerprint, axis=1)[:, ::-1]  # descending along code dim
        confidence = (sorted_fp[:, 0] - sorted_fp[:, 1]) / (sorted_fp[:, 0] + 1e-8)

        return codes, confidence

    def build_recall_tag(self, codes: np.ndarray, features: Dict[str, np.ndarray],
                         session_id: str) -> Dict[str, Any]:
        """
        Build a recall tag for cross-session persistence.

        Args:
            codes: (batch,) semantic code indices
            features: feature dict from extract_features
            session_id: current session identifier

        Returns:
            Recall tag suitable for Theorex storage
        """
        code = int(codes[0]) if codes.size == 1 else int(codes[0])  # Use first
        fingerprint = features["fingerprint"][0] if features["fingerprint"].shape[0] == 1 \
                     else features["fingerprint"][0]

        # Deterministic hash for deduplication
        hash_input = f"{session_id}:{code}:{SEED}"
        tag_hash = hashlib.sha256(hash_input.encode()).hexdigest()[:16]

        return {
            "code": code,
            "fingerprint": fingerprint.tolist(),
            "tag_hash": tag_hash,
            "avg_magnitude": float(features["magnitude"].mean()),
            "norm": float(features["norms"].mean()) if "norms" in features else 1.0,
            "session": session_id
        }

    def index_batch(self, rotated_kv: np.ndarray,
                   session_id: str = "default") -> Tuple[np.ndarray, List[Dict]]:
        """
        Full semantic indexing pipeline.

        Args:
            rotated_kv: (batch, d) rotated activation vectors
            session_id: session identifier for recall tags

        Returns:
            codes: (batch,) semantic code indices
            recall_tags: list of recall tag dicts
        """
        features = self.extract_features(rotated_kv)
        codes, confidence = self.assign_codes(features)

        recall_tags = []
        for i in range(codes.shape[0]):
            single_features = {
                "magnitude": features["magnitude"][i:i+1],
                "ratios": features["ratios"][i:i+1],
                "fingerprint": features["fingerprint"][i:i+1],
                "norms": features["norms"][i:i+1] if "norms" in features else None
            }
            tag = self.build_recall_tag(codes[i:i+1], single_features, session_id)
            tag["confidence"] = float(confidence[i])
            recall_tags.append(tag)

        return codes, recall_tags

    def recall_similar(self, query_fingerprint: np.ndarray,
                      recall_tags: List[Dict],
                      top_k: int = 5) -> List[Dict]:
        """
        Retrieve most similar past recall tags.

        Args:
            query_fingerprint: (n_codes,) query vector
            recall_tags: list of stored recall tags
            top_k: number of results to return

        Returns:
            Top-k similar recall tags, sorted by similarity
        """
        if not recall_tags:
            return []

        stored_fps = np.array([t["fingerprint"] for t in recall_tags])
        similarities = query_fingerprint @ stored_fps.T

        top_indices = np.argsort(similarities)[::-1][:top_k]

        results = []
        for idx in top_indices:
            tag = recall_tags[idx].copy()
            tag["similarity"] = float(similarities[idx])
            results.append(tag)

        return results


def test():
    """Test semantic index."""
    d = 128
    n_codes = 256

    si = SemanticIndex(d=d, n_codes=n_codes)

    # Synthetic rotated KV (simulate PlanarQuant output)
    np.random.seed(42)
    batch = 8
    rotated_kv = rng.standard_normal((batch, d)).astype(np.float32)

    # Index
    codes, recall_tags = si.index_batch(rotated_kv, session_id="test-session")

    print(f"=== SemanticIndex Test ===")
    print(f"Batch: {batch}, Codes assigned: {len(np.unique(codes))} unique")
    print(f"First recall tag: code={recall_tags[0]['code']}, "
          f"hash={recall_tags[0]['tag_hash']}, conf={recall_tags[0]['confidence']:.3f}")

    # Recall test
    query = recall_tags[0]["fingerprint"]
    similar = si.recall_similar(np.array(query), recall_tags, top_k=3)
    print(f"Recall test: found {len(similar)} similar")

    return codes, recall_tags


if __name__ == "__main__":
    test()
