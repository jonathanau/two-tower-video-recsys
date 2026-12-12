from __future__ import annotations

import json
import random
from dataclasses import asdict
from pathlib import Path

import hnswlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from two_tower_recsys.data import (
    DataArtifacts,
    TwoTowerExamplesDataset,
    collate_examples,
    compute_item_log_probabilities,
    prepare_data,
    write_data_artifacts,
)
from two_tower_recsys.metrics import catalog_coverage, mrr_at_k, ndcg_at_k, recall_at_k
from two_tower_recsys.model import TwoTowerConfig, TwoTowerModel
from two_tower_recsys.retrieval import query_hnsw_unseen


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_retrieval(
    model: TwoTowerModel,
    examples: list[tuple[int, list[int], int]],
    *,
    num_items: int,
    pad_item_index: int,
    k: int = 10,
    batch_size: int = 512,
    device: str,
    seen_histories: list[list[int]] | None = None,
) -> dict[str, object]:
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    if not examples or num_items <= 0:
        return {
            "recall": 0.0,
            "mrr": 0.0,
            "ndcg": 0.0,
            "coverage": 0.0,
            "topk_indices": torch.empty((0, 0), dtype=torch.long),
        }
    if seen_histories is not None and len(seen_histories) != len(examples):
        raise ValueError(
            f"seen_histories length ({len(seen_histories)}) must match examples length ({len(examples)})"
        )

    model.eval()

    all_item_ids = torch.arange(num_items, device=device, dtype=torch.long)
    item_vecs = model.encode_items(all_item_ids)

    ds = TwoTowerExamplesDataset(examples)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_examples(b, pad_item_index=pad_item_index),
    )

    hits: list[torch.Tensor] = []
    ranks: list[torch.Tensor] = []
    topk_batches: list[torch.Tensor] = []
    recommended_items: list[torch.Tensor] = []

    offset = 0
    for user_ids, histories, lengths, targets in dl:
        bsz = user_ids.shape[0]
        user_ids = user_ids.to(device)
        histories = histories.to(device)
        lengths = lengths.to(device)
        targets = targets.to(device)

        user_vecs = model.encode_users(user_ids, histories, lengths)
        scores = user_vecs @ item_vecs.T

        for i in range(bsz):
            items_to_mask = seen_histories[offset + i] if seen_histories is not None else histories[i].tolist()
            valid_items = [it for it in items_to_mask if it != pad_item_index and 0 <= it < num_items]
            if valid_items:
                scores[i, valid_items] = -1e9
        offset += bsz

        topk_res = torch.topk(scores, k=min(k, num_items), dim=-1)
        topk = topk_res.indices
        valid_rec_mask = topk_res.values > -1e8
        matches = topk.eq(targets.unsqueeze(1))
        hit_batch = matches.any(dim=1)
        rank_batch = torch.where(
            hit_batch,
            matches.float().argmax(dim=1) + 1,
            torch.zeros_like(targets),
        )
        hits.append(hit_batch.cpu())
        ranks.append(rank_batch.cpu())
        topk_batches.append(topk.cpu())
        recommended_items.append(topk[valid_rec_mask].cpu())

    hit_mask = torch.cat(hits)
    rank_tensor = torch.cat(ranks)
    topk_all = torch.cat(topk_batches, dim=0)
    rec_flat = torch.cat(recommended_items) if recommended_items else torch.empty(0, dtype=torch.long)

    return {
        "recall": recall_at_k(hit_mask),
        "mrr": mrr_at_k(rank_tensor),
        "ndcg": ndcg_at_k(rank_tensor),
        "coverage": catalog_coverage(rec_flat, num_items),
        "topk_indices": topk_all,
    }


@torch.no_grad()
def evaluate_recall_mrr(
    model: TwoTowerModel,
    examples: list[tuple[int, list[int], int]],
    *,
    num_items: int,
    pad_item_index: int,
    k: int = 10,
    batch_size: int = 512,
    device: str,
    seen_histories: list[list[int]] | None = None,
) -> tuple[float, float]:
    res = evaluate_retrieval(
        model,
        examples,
        num_items=num_items,
        pad_item_index=pad_item_index,
        k=k,
        batch_size=batch_size,
        device=device,
        seen_histories=seen_histories,
    )
    return float(res["recall"]), float(res["mrr"])


@torch.no_grad()
def evaluate_ann_parity(
    model: TwoTowerModel,
    ann: hnswlib.Index,
    examples: list[tuple[int, list[int], int]],
    *,
    exact_topk: torch.Tensor,
    num_items: int,
    pad_item_index: int,
    k: int = 10,
    batch_size: int = 512,
    device: str,
    seen_histories: list[list[int]] | None = None,
    base_ef: int = 50,
) -> dict[str, float]:
    if not examples or num_items <= 0:
        return {
            "ann_recall": 0.0,
            "ann_mrr": 0.0,
            "ann_ndcg": 0.0,
            "ann_coverage": 0.0,
            "ann_exact_overlap": 0.0,
        }
    if seen_histories is not None and len(seen_histories) != len(examples):
        raise ValueError(
            f"seen_histories length ({len(seen_histories)}) must match examples length ({len(examples)})"
        )

    model.eval()
    ds = TwoTowerExamplesDataset(examples)
    dl = DataLoader(
        ds,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=lambda b: collate_examples(b, pad_item_index=pad_item_index),
    )

    hits: list[bool] = []
    ranks: list[int] = []
    overlaps: list[float] = []
    ann_recommended: list[int] = []

    offset = 0
    for user_ids, histories, lengths, targets in dl:
        bsz = user_ids.shape[0]
        user_vecs = model.encode_users(
            user_ids.to(device),
            histories.to(device),
            lengths.to(device),
        ).cpu().numpy().astype(np.float32)

        for i in range(bsz):
            seen_list = seen_histories[offset + i] if seen_histories is not None else histories[i].tolist()
            seen_set = {int(it) for it in seen_list if it != pad_item_index and 0 <= int(it) < num_items}
            ann_indices = query_hnsw_unseen(
                ann,
                user_vecs[i],
                k=k,
                num_items=num_items,
                seen=seen_set,
                base_ef=base_ef,
            )
            ann_recommended.extend(ann_indices)

            target_idx = int(targets[i].item())
            if target_idx in ann_indices:
                hits.append(True)
                ranks.append(ann_indices.index(target_idx) + 1)
            else:
                hits.append(False)
                ranks.append(0)

            avail = max(1, min(k, num_items - len(seen_set)))
            exact_set = set(exact_topk[offset + i].tolist()[:avail])
            overlaps.append(len(set(ann_indices) & exact_set) / avail)
        offset += bsz

    hit_mask = torch.tensor(hits, dtype=torch.bool)
    rank_tensor = torch.tensor(ranks, dtype=torch.long)
    rec_tensor = torch.tensor(ann_recommended, dtype=torch.long)
    return {
        "ann_recall": recall_at_k(hit_mask),
        "ann_mrr": mrr_at_k(rank_tensor),
        "ann_ndcg": ndcg_at_k(rank_tensor),
        "ann_coverage": catalog_coverage(rec_tensor, num_items),
        "ann_exact_overlap": float(sum(overlaps) / len(overlaps)) if overlaps else 0.0,
    }


def train_two_tower(
    *,
    data_dir: Path,
    artifacts_dir: Path,
    epochs: int = 5,
    batch_size: int = 256,
    embedding_dim: int = 64,
    max_history_len: int = 50,
    min_rating: float = 4.0,
    min_user_interactions: int = 4,
    transformer_layers: int = 2,
    transformer_heads: int = 4,
    dropout: float = 0.1,
    temperature: float = 0.07,
    history_pooling: str = "mean",
    causal_history: bool = False,
    recency_positional: bool = True,
    norm_first: bool = True,
    user_id_dropout: float = 0.1,
    loss_mode: str = "symmetric",
    mask_collisions: bool = True,
    logq_correction: bool = False,
    hnsw_m: int = 16,
    hnsw_ef_construction: int = 200,
    hnsw_ef: int = 50,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    seed: int = 42,
    device: str = "cpu",
    k_eval: int = 10,
) -> dict[str, float | int]:
    if epochs < 1:
        raise ValueError(f"epochs must be at least 1, got {epochs}")
    if batch_size < 1:
        raise ValueError(f"batch_size must be at least 1, got {batch_size}")
    if k_eval < 1:
        raise ValueError(f"k_eval must be at least 1, got {k_eval}")
    if hnsw_m < 1 or hnsw_ef_construction < 1 or hnsw_ef < 1:
        raise ValueError("hnsw_m, hnsw_ef_construction, and hnsw_ef must be positive")

    # Validate model hyperparameters upfront before data loading/download side effects.
    TwoTowerConfig(
        num_users=1,
        num_items=1,
        num_genres=0,
        embedding_dim=embedding_dim,
        max_history_len=max_history_len,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        dropout=dropout,
        temperature=temperature,
        history_pooling=history_pooling,
        causal_history=causal_history,
        recency_positional=recency_positional,
        norm_first=norm_first,
        user_id_dropout=user_id_dropout,
        loss_mode=loss_mode,
        mask_collisions=mask_collisions,
        logq_correction=logq_correction,
    )

    _set_seed(seed)

    data: DataArtifacts = prepare_data(
        data_dir,
        min_rating=min_rating,
        max_history_len=max_history_len,
        min_user_interactions=min_user_interactions,
    )

    num_users = len(data.mappings.index_to_user_id)
    num_items = len(data.mappings.index_to_item_id)
    if num_users == 0 or num_items == 0 or not data.train_examples:
        raise ValueError(
            "No training examples available after filtering "
            f"(users={num_users}, items={num_items}, train_examples={len(data.train_examples)})"
        )

    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    write_data_artifacts(artifacts_dir, data)

    config = TwoTowerConfig(
        num_users=num_users,
        num_items=num_items,
        num_genres=len(data.genre_names),
        embedding_dim=embedding_dim,
        max_history_len=max_history_len,
        transformer_layers=transformer_layers,
        transformer_heads=transformer_heads,
        dropout=dropout,
        temperature=temperature,
        history_pooling=history_pooling,
        causal_history=causal_history,
        recency_positional=recency_positional,
        norm_first=norm_first,
        user_id_dropout=user_id_dropout,
        loss_mode=loss_mode,
        mask_collisions=mask_collisions,
        logq_correction=logq_correction,
    )

    model = TwoTowerModel(
        config,
        pad_item_index=data.mappings.pad_item_index,
        item_genre_ids_by_index=data.item_genre_ids_by_index,
    ).to(device)
    if logq_correction:
        model.set_item_log_q(compute_item_log_probabilities(data.train_examples, num_items))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    train_ds = TwoTowerExamplesDataset(data.train_examples)
    train_dl = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train_ds) > batch_size,
        collate_fn=lambda b: collate_examples(b, pad_item_index=data.mappings.pad_item_index),
    )

    val_seen = [data.user_histories_by_index[u][:-2] for u, _, _ in data.val_examples]
    test_seen = [data.user_histories_by_index[u][:-1] for u, _, _ in data.test_examples]

    log_path = artifacts_dir / "train_log.jsonl"
    log_path.write_text("")

    best_val = (-1.0, -1.0)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_steps = 0

        pbar = tqdm(train_dl, desc=f"epoch {epoch}/{epochs}")
        for user_ids, histories, lengths, targets in pbar:
            user_ids = user_ids.to(device)
            histories = histories.to(device)
            lengths = lengths.to(device)
            targets = targets.to(device)

            user_vecs = model.encode_users(user_ids, histories, lengths)
            item_vecs = model.encode_items(targets)

            loss = model.in_batch_softmax_loss(user_vecs, item_vecs, target_item_ids=targets)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            total_loss += float(loss.item())
            n_steps += 1
            pbar.set_postfix(loss=f"{total_loss / max(1, n_steps):.4f}")

        val_recall, val_mrr = evaluate_recall_mrr(
            model,
            data.val_examples,
            num_items=config.num_items,
            pad_item_index=data.mappings.pad_item_index,
            k=k_eval,
            device=device,
            seen_histories=val_seen,
        )

        if (val_recall, val_mrr) > best_val:
            best_val = (val_recall, val_mrr)

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "config": asdict(config),
                    "pad_item_index": data.mappings.pad_item_index,
                },
                artifacts_dir / "model.pt",
            )

        with log_path.open("a") as f:
            f.write(
                json.dumps(
                    {
                        "epoch": epoch,
                        "train_loss": total_loss / max(1, n_steps),
                        "val_recall": val_recall,
                        "val_mrr": val_mrr,
                        "temperature": float(model.temperature().item()),
                    }
                )
                + "\n"
            )

    ckpt = torch.load(artifacts_dir / "model.pt", map_location=device, weights_only=True)
    model2 = TwoTowerModel.from_checkpoint(
        ckpt,
        device=device,
        item_genre_ids_by_index=data.item_genre_ids_by_index,
    )
    model2.eval()

    with torch.no_grad():
        all_item_ids = torch.arange(config.num_items, device=device, dtype=torch.long)
        item_vecs = model2.encode_items(all_item_ids).cpu().numpy()

    item_vecs = np.asarray(item_vecs, dtype=np.float32)
    np.save(artifacts_dir / "item_embeddings.npy", item_vecs)

    ann = hnswlib.Index(space="ip", dim=int(item_vecs.shape[1]))
    ann.init_index(max_elements=int(item_vecs.shape[0]), ef_construction=hnsw_ef_construction, M=hnsw_m)
    ann.add_items(item_vecs, ids=np.arange(int(item_vecs.shape[0])))
    ann.set_ef(hnsw_ef)
    ann.save_index(str(artifacts_dir / "hnsw_index.bin"))
    with (artifacts_dir / "hnsw_config.json").open("w") as f:
        json.dump({"M": hnsw_m, "ef_construction": hnsw_ef_construction, "ef": hnsw_ef}, f)

    exact_eval = evaluate_retrieval(
        model2,
        data.test_examples,
        num_items=config.num_items,
        pad_item_index=data.mappings.pad_item_index,
        k=k_eval,
        device=device,
        seen_histories=test_seen,
    )
    ann_eval = evaluate_ann_parity(
        model2,
        ann,
        data.test_examples,
        exact_topk=exact_eval["topk_indices"],  # type: ignore[arg-type]
        num_items=config.num_items,
        pad_item_index=data.mappings.pad_item_index,
        k=k_eval,
        device=device,
        seen_histories=test_seen,
        base_ef=hnsw_ef,
    )

    metrics: dict[str, float | int] = {
        "recall": float(exact_eval["recall"]),
        "mrr": float(exact_eval["mrr"]),
        "ndcg": float(exact_eval["ndcg"]),
        "coverage": float(exact_eval["coverage"]),
        "ann_recall": ann_eval["ann_recall"],
        "ann_mrr": ann_eval["ann_mrr"],
        "ann_ndcg": ann_eval["ann_ndcg"],
        "ann_coverage": ann_eval["ann_coverage"],
        "ann_exact_overlap": ann_eval["ann_exact_overlap"],
        "k": k_eval,
        "num_users": num_users,
        "num_items": num_items,
    }
    with (artifacts_dir / "test_metrics.json").open("w") as f:
        json.dump(metrics, f)

    return metrics
