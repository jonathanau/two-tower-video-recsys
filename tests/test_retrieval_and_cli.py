from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from two_tower_recsys.cli import main as cli_main
from two_tower_recsys.retrieval import TwoTowerRecommender
from two_tower_recsys.train import train_two_tower


def _write_retrieval_dataset(data_dir: Path, num_items: int = 12, user1_items: int = 8) -> None:
    ratings: list[tuple[int, int, float, int]] = []
    for step in range(user1_items):
        ratings.append((1, step + 1, 5.0, (step + 1) * 10))
    # Additional users covering remaining items (including items > user1_items) so all num_items stay active.
    for u in range(2, 6):
        user_items = [((u + step) % num_items) + 1 for step in range(4)]
        if u == 2:
            # Ensure every tail item (user1_items + 1 .. num_items) has interactions.
            for extra in range(user1_items + 1, num_items + 1):
                if extra not in user_items:
                    user_items.append(extra)
        for step, item_id in enumerate(user_items):
            ratings.append((u, item_id, 5.0, (step + 1) * 10))

    movies = [(i, f"Movie {i}", "Action" if i % 2 == 0 else "Comedy") for i in range(1, num_items + 1)]
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        data_dir / "ratings.csv", index=False
    )
    pd.DataFrame(movies, columns=["movieId", "title", "genres"]).to_csv(
        data_dir / "movies.csv", index=False
    )


def test_recommender_exclude_seen_k_edge_cases_and_bruteforce_fallback(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    _write_retrieval_dataset(data_dir, num_items=12, user1_items=8)

    train_two_tower(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        epochs=1,
        batch_size=8,
        embedding_dim=16,
        max_history_len=4,
        k_eval=3,
        seed=11,
    )

    rec = TwoTowerRecommender(artifacts_dir=art_dir, device="cpu")

    assert rec.recommend(raw_user_id=1, k=0, exclude_seen=True) == []
    assert rec.recommend(raw_user_id=1, k=0, exclude_seen=False) == []

    with pytest.raises(ValueError, match="non-negative"):
        rec.recommend(raw_user_id=1, k=-1)
    with pytest.raises(KeyError, match="Unknown user_id"):
        rec.recommend(raw_user_id=99999, k=5)

    # User 1 saw items 1..8 (> max_history_len=4); exclude_seen=True must exclude all 8,
    # and requesting k=10 when only 4 unseen items exist must return 4 (not pad with seen items).
    recs_hnsw = rec.recommend(raw_user_id=1, k=10, exclude_seen=True)
    rec_ids_hnsw = [item_id for item_id, _, _ in recs_hnsw]
    assert len(rec_ids_hnsw) == 4
    assert set(rec_ids_hnsw) == {9, 10, 11, 12}
    scores_hnsw = [score for _, _, score in recs_hnsw]
    assert scores_hnsw == sorted(scores_hnsw, reverse=True)

    # Passing max_history_len > trained model max_history_len must safely cap without crashing.
    recs_wide_hist = rec.recommend(raw_user_id=1, k=4, max_history_len=20, exclude_seen=True)
    assert len(recs_wide_hist) == 4

    # Remove HNSW index to verify brute-force fallback matches exactly.
    (art_dir / "hnsw_index.bin").unlink()
    rec_exact = TwoTowerRecommender(artifacts_dir=art_dir, device="cpu")
    assert rec_exact.ann is None
    recs_exact = rec_exact.recommend(raw_user_id=1, k=10, exclude_seen=True)
    assert [x[0] for x in recs_exact] == rec_ids_hnsw
    assert [x[2] for x in recs_exact] == pytest.approx(scores_hnsw, abs=1e-6)


def test_recommender_hnsw_scales_ef_for_large_seen_history(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    # 70 items, user 1 watched 65 items (> default ef=50).
    _write_retrieval_dataset(data_dir, num_items=70, user1_items=65)

    train_two_tower(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        epochs=1,
        batch_size=16,
        embedding_dim=16,
        max_history_len=10,
        k_eval=5,
        seed=5,
    )

    rec = TwoTowerRecommender(artifacts_dir=art_dir, device="cpu")
    recs = rec.recommend(raw_user_id=1, k=5, exclude_seen=True)
    assert len(recs) == 5
    assert set(item_id for item_id, _, _ in recs) == {66, 67, 68, 69, 70}


def test_cli_train_and_recommend_with_artifacts_dir_only(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "custom_artifacts"
    data_dir.mkdir()
    _write_retrieval_dataset(data_dir, num_items=10, user1_items=5)

    cli_main(
        [
            "train",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--embedding-dim",
            "16",
            "--max-history-len",
            "4",
            "--min-user-interactions",
            "4",
            "--k-eval",
            "3",
        ]
    )
    train_out = capsys.readouterr().out
    assert "test_recall@3=" in train_out
    assert "test_mrr@3=" in train_out

    # recommend with --artifacts-dir only (no --data-dir).
    cli_main(
        [
            "recommend",
            "--artifacts-dir",
            str(art_dir),
            "--user-id",
            "1",
            "--k",
            "3",
            "--exclude-seen",
        ]
    )
    rec_out = capsys.readouterr().out.rstrip().splitlines()
    assert len(rec_out) == 3
    assert rec_out[0].startswith(" 1. item_id=")

    with pytest.raises(SystemExit) as exc:
        cli_main(["recommend", "--user-id", "1"])
    assert exc.value.code == 2


def test_recommender_excludes_negative_ratings_and_cold_start_history(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()

    # User 1 has positive items 1..6 and explicitly dislikes item 10 (rating 1.0).
    ratings = [(1, i, 5.0, i * 10) for i in range(1, 7)] + [(1, 10, 1.0, 70)]
    for u in range(2, 6):
        user_items = [((u + step) % 10) + 1 for step in range(4)]
        if u == 2:
            for extra in range(7, 11):
                if extra not in user_items:
                    user_items.append(extra)
        for step, item_id in enumerate(user_items):
            ratings.append((u, item_id, 5.0, (step + 1) * 10))
    movies = [(i, f"Movie {i}", "Drama") for i in range(1, 11)]
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        data_dir / "ratings.csv", index=False
    )
    pd.DataFrame(movies, columns=["movieId", "title", "genres"]).to_csv(
        data_dir / "movies.csv", index=False
    )

    train_two_tower(
        data_dir=data_dir,
        artifacts_dir=art_dir,
        epochs=1,
        batch_size=8,
        embedding_dim=16,
        max_history_len=4,
        loss_mode="asymmetric",
        history_pooling="last",
        causal_history=True,
        user_id_dropout=0.2,
        k_eval=3,
        seed=9,
    )

    rec = TwoTowerRecommender(artifacts_dir=art_dir, device="cpu")
    recs = rec.recommend(raw_user_id=1, k=10, exclude_seen=True)
    rec_ids = [item_id for item_id, _, _ in recs]
    # Disliked item 10 and positive items 1..6 must all be excluded; only 7, 8, 9 remain.
    assert set(rec_ids) == {7, 8, 9}

    # Cold-start history recommendation ignores unknown IDs and excludes seen items.
    cold_recs = rec.recommend_from_history(raw_item_ids=[1, 2, 999999], k=3, exclude_seen=True)
    assert len(cold_recs) == 3
    assert all(item_id not in {1, 2} for item_id, _, _ in cold_recs)
    assert rec.recommend_from_history(raw_item_ids=[1, 2], k=0) == []

    with pytest.raises(ValueError, match="non-negative"):
        rec.recommend_from_history(raw_item_ids=[1, 2], k=-1)
    with pytest.raises(ValueError, match="item catalog"):
        rec.recommend_from_history(raw_item_ids=[999999], k=3)


def test_cli_phase2_train_flags_and_history_items_recommend(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data_dir = tmp_path / "data"
    art_dir = tmp_path / "artifacts"
    data_dir.mkdir()
    _write_retrieval_dataset(data_dir, num_items=10, user1_items=5)

    cli_main(
        [
            "train",
            "--data-dir",
            str(data_dir),
            "--artifacts-dir",
            str(art_dir),
            "--epochs",
            "1",
            "--batch-size",
            "8",
            "--embedding-dim",
            "16",
            "--max-history-len",
            "4",
            "--loss-mode",
            "asymmetric",
            "--mask-collisions",
            "--logq-correction",
            "--history-pooling",
            "last",
            "--causal-history",
            "--user-id-dropout",
            "0.2",
            "--hnsw-m",
            "8",
            "--hnsw-ef-construction",
            "40",
            "--hnsw-ef",
            "25",
            "--k-eval",
            "3",
        ]
    )
    train_out = capsys.readouterr().out
    assert "test_ndcg@3=" in train_out
    assert "coverage=" in train_out
    assert "ann_overlap@3=" in train_out

    cli_main(
        [
            "recommend",
            "--artifacts-dir",
            str(art_dir),
            "--history-items",
            "1, 2, 3",
            "--k",
            "3",
            "--exclude-seen",
        ]
    )
    cold_out = capsys.readouterr().out.rstrip().splitlines()
    assert len(cold_out) == 3

    with pytest.raises(SystemExit) as exc_both:
        cli_main(
            [
                "recommend",
                "--artifacts-dir",
                str(art_dir),
                "--user-id",
                "1",
                "--history-items",
                "1,2",
            ]
        )
    assert exc_both.value.code == 2

    with pytest.raises(SystemExit) as exc_bad_hist:
        cli_main(
            [
                "recommend",
                "--artifacts-dir",
                str(art_dir),
                "--history-items",
                "1,abc",
            ]
        )
    assert exc_bad_hist.value.code == 2
