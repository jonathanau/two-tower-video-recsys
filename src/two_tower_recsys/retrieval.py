from __future__ import annotations

from pathlib import Path

import hnswlib
import numpy as np
import torch

from two_tower_recsys.data import read_data_artifacts
from two_tower_recsys.model import TwoTowerConfig, TwoTowerModel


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

        ckpt = torch.load(artifacts_dir / "model.pt", map_location=device, weights_only=True)
        cfg = TwoTowerConfig(**ckpt["config"])

        self.model = TwoTowerModel(
            cfg,
            pad_item_index=int(ckpt["pad_item_index"]),
            item_genre_ids_by_index=self.item_genre_ids_by_index,
        ).to(device)
        self.model.load_state_dict(ckpt["model_state_dict"], strict=True)
        self.model.eval()

        item_vecs = np.load(artifacts_dir / "item_embeddings.npy")
        self.item_vecs = np.asarray(item_vecs, dtype=np.float32)

        self.ann: hnswlib.Index | None = None
        index_path = artifacts_dir / "hnsw_index.bin"
        if index_path.exists() and self.item_vecs.shape[0] > 0:
            ann = hnswlib.Index(space="ip", dim=int(self.item_vecs.shape[1]))
            ann.load_index(str(index_path), max_elements=int(self.item_vecs.shape[0]))
            ann.set_ef(50)
            self.ann = ann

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

        # Build seen set from untruncated history before capping sequence length for the model.
        seen: set[int] = (
            {int(it) for it in full_hist if 0 <= int(it) < num_items} if exclude_seen else set()
        )

        if max_history_len is None:
            max_history_len = self.model.config.max_history_len
        if max_history_len <= 0:
            raise ValueError(f"max_history_len must be positive, got {max_history_len}")

        effective_len = min(int(max_history_len), self.model.config.max_history_len)
        hist = full_hist[-effective_len:]

        available = num_items - len(seen)
        target_k = int(min(k, available))
        if target_k <= 0:
            return []

        histories = torch.tensor([hist], dtype=torch.long, device=self.device)
        lengths = torch.tensor([len(hist)], dtype=torch.long, device=self.device)
        user_ids = torch.tensor([user_idx], dtype=torch.long, device=self.device)

        with torch.no_grad():
            user_vec_t = self.model.encode_users(user_ids, histories, lengths)

        user_vec = user_vec_t.squeeze(0).detach().cpu().numpy().astype(np.float32)

        item_indices: list[int] = []
        if self.ann is not None:
            requested = int(min(num_items, max(target_k * 5, target_k + len(seen))))
            while True:
                self.ann.set_ef(max(50, target_k * 10, requested))
                labels, _ = self.ann.knn_query(user_vec.reshape(1, -1), k=requested)
                item_indices = []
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
                    break
                requested = int(min(num_items, requested * 2))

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
