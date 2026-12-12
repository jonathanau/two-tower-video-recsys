from __future__ import annotations

import json
from pathlib import Path

import hnswlib
import numpy as np
import torch

from two_tower_recsys.data import read_data_artifacts, read_user_seen_items
from two_tower_recsys.model import TwoTowerModel


def query_hnsw_unseen(
    ann: hnswlib.Index,
    user_vec: np.ndarray,
    *,
    k: int,
    num_items: int,
    seen: set[int],
    base_ef: int = 50,
) -> list[int]:
    """Query HNSW for up to k unseen item indices, scaling ef with requested candidates."""
    if k <= 0 or num_items <= 0:
        return []

    available = num_items - len(seen)
    target_k = int(min(k, available))
    if target_k <= 0:
        return []

    requested = int(min(num_items, max(target_k * 5, target_k + len(seen))))
    query_vec = np.asarray(user_vec, dtype=np.float32).reshape(1, -1)
    while True:
        ann.set_ef(max(int(base_ef), target_k * 10, requested))
        labels, _ = ann.knn_query(query_vec, k=requested)
        item_indices: list[int] = []
        seen_in_results: set[int] = set()
        for idx in labels[0].tolist():
            ii = int(idx)
            if ii < 0 or ii >= num_items or ii in seen or ii in seen_in_results:
                continue
            seen_in_results.add(ii)
            item_indices.append(ii)
            if len(item_indices) >= target_k:
                break

        if len(item_indices) >= target_k or requested >= num_items:
            return item_indices
        requested = int(min(num_items, requested * 2))


class TwoTowerRecommender:
    def __init__(
        self,
        *,
        artifacts_dir: Path,
        device: str = "cpu",
    ) -> None:
        artifacts_dir = Path(artifacts_dir)
        self.artifacts_dir = artifacts_dir
        self.device = device

        (
            self.mappings,
            self.item_titles_by_index,
            self.item_genre_ids_by_index,
            self.genre_names,
            self.user_histories_by_index,
        ) = read_data_artifacts(artifacts_dir)
        self.user_seen_by_index = read_user_seen_items(
            artifacts_dir, fallback=self.user_histories_by_index
        )

        ckpt = torch.load(artifacts_dir / "model.pt", map_location=device, weights_only=True)
        self.model = TwoTowerModel.from_checkpoint(
            ckpt,
            device=device,
            item_genre_ids_by_index=self.item_genre_ids_by_index,
        )
        self.model.eval()

        item_vecs = np.load(artifacts_dir / "item_embeddings.npy")
        self.item_vecs = np.asarray(item_vecs, dtype=np.float32)

        self.base_ef = 50
        hnsw_cfg_path = artifacts_dir / "hnsw_config.json"
        if hnsw_cfg_path.exists():
            with hnsw_cfg_path.open("r") as f:
                self.base_ef = int(json.load(f).get("ef", 50))

        self.ann: hnswlib.Index | None = None
        index_path = artifacts_dir / "hnsw_index.bin"
        if index_path.exists() and self.item_vecs.shape[0] > 0:
            ann = hnswlib.Index(space="ip", dim=int(self.item_vecs.shape[1]))
            ann.load_index(str(index_path), max_elements=int(self.item_vecs.shape[0]))
            ann.set_ef(self.base_ef)
            self.ann = ann

    def _effective_history(self, items: list[int], max_history_len: int | None) -> list[int]:
        if max_history_len is None:
            max_history_len = self.model.config.max_history_len
        if max_history_len <= 0:
            raise ValueError(f"max_history_len must be positive, got {max_history_len}")
        effective_len = min(int(max_history_len), self.model.config.max_history_len)
        return items[-effective_len:]

    def _recommend_from_context(
        self,
        *,
        user_index: int,
        hist: list[int],
        seen: set[int],
        k: int,
    ) -> list[tuple[int, str, float]]:
        num_items = int(self.item_vecs.shape[0])
        available = num_items - len(seen)
        target_k = int(min(k, available))
        if target_k <= 0:
            return []

        histories = torch.tensor([hist], dtype=torch.long, device=self.device)
        lengths = torch.tensor([len(hist)], dtype=torch.long, device=self.device)
        user_ids = torch.tensor([user_index], dtype=torch.long, device=self.device)

        with torch.no_grad():
            user_vec_t = self.model.encode_users(user_ids, histories, lengths)

        user_vec = user_vec_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

        item_indices: list[int] = []
        if self.ann is not None:
            item_indices = query_hnsw_unseen(
                self.ann,
                user_vec,
                k=target_k,
                num_items=num_items,
                seen=seen,
                base_ef=self.base_ef,
            )

        if len(item_indices) < target_k:
            scores_all = (self.item_vecs @ user_vec).copy()
            if seen:
                scores_all[list(seen)] = -1e9

            topk = np.argpartition(-scores_all, kth=target_k - 1)[:target_k]
            topk = topk[np.argsort(-scores_all[topk])]
            item_indices = [int(x) for x in topk.tolist()]

        scores_k = self.item_vecs[item_indices] @ user_vec
        order = np.argsort(-scores_k)

        out: list[tuple[int, str, float]] = []
        for pos in order.tolist():
            item_idx = item_indices[pos]
            score = float(scores_k[pos])
            raw_item_id = self.mappings.index_to_item_id[item_idx]
            title = self.item_titles_by_index[item_idx] if item_idx < len(self.item_titles_by_index) else ""
            out.append((int(raw_item_id), str(title), score))

        return out

    def recommend(
        self,
        *,
        raw_user_id: int,
        k: int = 10,
        max_history_len: int | None = None,
        exclude_seen: bool = True,
    ) -> list[tuple[int, str, float]]:
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")
        if raw_user_id not in self.mappings.user_id_to_index:
            raise KeyError(f"Unknown user_id={raw_user_id}")
        if k == 0:
            return []

        user_idx = self.mappings.user_id_to_index[raw_user_id]
        num_items = int(self.item_vecs.shape[0])

        full_hist = self.user_histories_by_index.get(user_idx, [])
        if len(full_hist) == 0:
            raise ValueError(f"User {raw_user_id} has no history")

        seen_source = self.user_seen_by_index.get(user_idx, full_hist)
        seen: set[int] = (
            {int(it) for it in seen_source if 0 <= int(it) < num_items} if exclude_seen else set()
        )
        hist = self._effective_history(full_hist, max_history_len)
        return self._recommend_from_context(user_index=user_idx, hist=hist, seen=seen, k=k)

    def recommend_from_history(
        self,
        *,
        raw_item_ids: list[int],
        k: int = 10,
        max_history_len: int | None = None,
        exclude_seen: bool = True,
    ) -> list[tuple[int, str, float]]:
        """Generate cold-start recommendations for a history of raw item IDs using the OOV user embedding."""
        if k < 0:
            raise ValueError(f"k must be non-negative, got {k}")

        mapped_hist = [
            self.mappings.item_id_to_index[int(it)]
            for it in raw_item_ids
            if int(it) in self.mappings.item_id_to_index
        ]
        if not mapped_hist:
            raise ValueError("None of the provided raw_item_ids exist in the item catalog")
        if k == 0:
            return []

        seen: set[int] = set(mapped_hist) if exclude_seen else set()
        hist = self._effective_history(mapped_hist, max_history_len)
        return self._recommend_from_context(
            user_index=self.model.oov_user_index,
            hist=hist,
            seen=seen,
            k=k,
        )
