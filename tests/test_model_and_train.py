from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest
import torch

from two_tower_recsys.model import TwoTowerConfig, TwoTowerModel
from two_tower_recsys.train import evaluate_recall_mrr, train_two_tower


def _write_small_csv_dataset(data_dir: Path, num_users: int = 4, items_per_user: int = 5) -> None:
    ratings: list[tuple[int, int, float, int]] = []
    max_item = items_per_user + num_users
    for u in range(1, num_users + 1):
        for step in range(items_per_user):
            item_id = ((u + step) % max_item) + 1
            ratings.append((u, item_id, 5.0, (step + 1) * 10))
    movies = [(i, f"Movie {i}", "Action|Comedy" if i % 2 == 0 else "Drama") for i in range(1, max_item + 1)]
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        data_dir / "ratings.csv", index=False
    )
    pd.DataFrame(movies, columns=["movieId", "title", "genres"]).to_csv(
        data_dir / "movies.csv", index=False
    )


def test_config_validation() -> None:
    with pytest.raises(ValueError, match="divisible"):
        TwoTowerConfig(num_users=4, num_items=4, num_genres=2, embedding_dim=10, transformer_heads=4)
    with pytest.raises(ValueError, match="temperature"):
        TwoTowerConfig(num_users=4, num_items=4, num_genres=2, temperature=0.0)
    with pytest.raises(ValueError, match="dropout"):
        TwoTowerConfig(num_users=4, num_items=4, num_genres=2, dropout=1.0)
    with pytest.raises(ValueError, match="max_history_len"):
        TwoTowerConfig(num_users=4, num_items=4, num_genres=2, max_history_len=0)


def test_model_normalization_all_pad_and_seq_len_guards() -> None:
    cfg = TwoTowerConfig(
        num_users=3,
        num_items=5,
        num_genres=2,
        embedding_dim=16,
        max_history_len=4,
        transformer_layers=1,
        transformer_heads=4,
        dropout=0.0,
    )
    model = TwoTowerModel(cfg, pad_item_index=5, item_genre_ids_by_index=[[0], [1], [], [0, 1], [1]])
    model.eval()

    user_ids = torch.tensor([0, 1], dtype=torch.long)
    # Row 0 is completely padded; row 1 has valid items.
    histories = torch.tensor([[5, 5, 5], [0, 1, 5]], dtype=torch.long)
    lengths = torch.tensor([0, 2], dtype=torch.long)

    user_vecs = model.encode_users(user_ids, histories, lengths)
    item_vecs = model.encode_items(torch.tensor([0, 1, 2], dtype=torch.long))

    assert torch.isfinite(user_vecs).all()
    assert torch.allclose(user_vecs.norm(dim=-1), torch.ones(2), atol=1e-5)
    assert torch.allclose(item_vecs.norm(dim=-1), torch.ones(3), atol=1e-5)

    # Empty sequence length (seq_len == 0) is also safe.
    empty_vecs = model.encode_users(user_ids, torch.empty((2, 0), dtype=torch.long), torch.zeros(2, dtype=torch.long))
    assert torch.isfinite(empty_vecs).all()

    # Gradient check when all-padded row is present.
    model.train()
    loss = model.in_batch_softmax_loss(
        model.encode_users(user_ids, histories, lengths),
        model.encode_items(torch.tensor([2, 3], dtype=torch.long)),
    )
    loss.backward()
    for param in model.parameters():
        if param.grad is not None:
            assert torch.isfinite(param.grad).all()

    # Exceeding max_history_len fails explicitly rather than silently clamping positions.
    with pytest.raises(ValueError, match="max_history_len"):
        model.encode_users(torch.tensor([0]), torch.zeros((1, 5), dtype=torch.long))


def test_evaluate_recall_mrr_masks_full_seen_histories(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = TwoTowerConfig(
        num_users=1,
        num_items=4,
        num_genres=1,
        embedding_dim=8,
        max_history_len=2,
        transformer_layers=1,
        transformer_heads=2,
    )
    model = TwoTowerModel(cfg, pad_item_index=4)

    # Deterministic embeddings: item 2 scores highest (0.99), target item 3 scores second (0.80).
    item_matrix = torch.tensor(
        [
            [0.10, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.20, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.99, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.80, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    user_matrix = torch.tensor([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    monkeypatch.setattr(model, "encode_items", lambda ids: item_matrix[ids])
    monkeypatch.setattr(model, "encode_users", lambda u, h, l: user_matrix.expand(u.shape[0], -1))

    # Truncated history only includes [0, 1]; item 2 was watched earlier outside the window.
    examples = [(0, [0, 1], 3)]

    recall_window, mrr_window = evaluate_recall_mrr(
        model,
        examples,
        num_items=4,
        pad_item_index=4,
        k=1,
        device="cpu",
    )
    assert recall_window == 0.0
    assert mrr_window == 0.0

    recall_full, mrr_full = evaluate_recall_mrr(
        model,
        examples,
        num_items=4,
        pad_item_index=4,
        k=1,
        device="cpu",
        seen_histories=[[0, 1, 2]],
    )
    assert recall_full == 1.0
    assert mrr_full == 1.0


def test_train_two_tower_small_batch_and_log_overwrite(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    _write_small_csv_dataset(data_dir, num_users=3, items_per_user=5)

    # len(train_examples) == 6 < batch_size=64; must still train instead of dropping all batches.
    metrics = train_two_tower(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        epochs=2,
        batch_size=64,
        embedding_dim=16,
        max_history_len=4,
        k_eval=3,
        seed=7,
    )
    assert set(metrics.keys()) == {"recall", "mrr", "k", "num_users", "num_items"}
    assert (art_dir / "model.pt").exists()
    assert (art_dir / "item_embeddings.npy").exists()
    assert (art_dir / "hnsw_index.bin").exists()
    assert (art_dir / "test_metrics.json").exists()

    lines = (art_dir / "train_log.jsonl").read_text().strip().splitlines()
    assert len(lines) == 2
    first_row = json.loads(lines[0])
    assert {"epoch", "train_loss", "val_recall", "val_mrr", "temperature"} <= set(first_row.keys())
    assert first_row["train_loss"] > 0.0

    # Re-running into the same artifacts_dir must overwrite train_log.jsonl instead of appending.
    train_two_tower(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        epochs=1,
        batch_size=64,
        embedding_dim=16,
        max_history_len=4,
        k_eval=3,
        seed=7,
    )
    lines_after = (art_dir / "train_log.jsonl").read_text().strip().splitlines()
    assert len(lines_after) == 1


def test_train_two_tower_empty_filtered_dataset_raises(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    pd.DataFrame([(1, 1, 1.0, 10)], columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        data_dir / "ratings.csv", index=False
    )
    pd.DataFrame([(1, "Movie 1", "Drama")], columns=["movieId", "title", "genres"]).to_csv(
        data_dir / "movies.csv", index=False
    )

    with pytest.raises(ValueError, match="No training examples"):
        train_two_tower(data_dir=data_dir, artifacts_dir=tmp_path / "artifacts", epochs=1)
