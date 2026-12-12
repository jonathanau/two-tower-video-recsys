from __future__ import annotations

import zipfile
from pathlib import Path

import pandas as pd
import pytest
import torch

from two_tower_recsys.data import (
    collate_examples,
    compute_item_log_probabilities,
    download_movielens_100k,
    prepare_data,
    read_user_seen_items,
    write_data_artifacts,
)


def _write_csv_dataset(
    data_dir: Path,
    ratings: list[tuple[int, int, float, int]],
    movies: list[tuple[int, str, str]] | list[tuple[int, str]],
    *,
    include_genres: bool = True,
) -> None:
    pd.DataFrame(ratings, columns=["userId", "movieId", "rating", "timestamp"]).to_csv(
        data_dir / "ratings.csv", index=False
    )
    cols = ["movieId", "title", "genres"] if include_genres else ["movieId", "title"]
    pd.DataFrame(movies, columns=cols).to_csv(data_dir / "movies.csv", index=False)


def test_prepare_data_filters_before_mapping_and_splits_temporally(tmp_path: Path) -> None:
    ratings = [
        # User 10: 5 positives (ordered 101..105 by timestamp) + 1 negative (< 4.0)
        (10, 101, 4.0, 10),
        (10, 102, 5.0, 20),
        (10, 103, 4.5, 30),
        (10, 104, 4.0, 40),
        (10, 105, 5.0, 50),
        (10, 106, 2.0, 60),
        # User 20: 4 positives
        (20, 101, 4.0, 11),
        (20, 103, 4.0, 21),
        (20, 104, 5.0, 31),
        (20, 102, 4.0, 41),
        # User 30: only 3 positives (dropped under default min_user_interactions=4)
        (30, 101, 5.0, 12),
        (30, 102, 5.0, 22),
        (30, 999, 5.0, 32),
    ]
    movies = [
        (101, "Movie 101", "Action|Sci-Fi"),
        (102, "Movie 102", "Comedy"),
        (103, "Movie 103", "Drama"),
        (104, "Movie 104", "Action"),
        (105, "Movie 105", "(no genres listed)"),
        (106, "Movie 106", "Horror"),
        (999, "Orphan Movie", "Thriller"),
    ]
    _write_csv_dataset(tmp_path, ratings, movies)

    data = prepare_data(tmp_path, min_rating=4.0, max_history_len=3)

    # User 30 and item 999 (and negative-only item 106) must not enter mappings.
    assert set(data.mappings.index_to_user_id) == {10, 20}
    assert set(data.mappings.index_to_item_id) == {101, 102, 103, 104, 105}
    assert 30 not in data.mappings.user_id_to_index
    assert 999 not in data.mappings.item_id_to_index

    u10 = data.mappings.user_id_to_index[10]
    i101 = data.mappings.item_id_to_index[101]
    i102 = data.mappings.item_id_to_index[102]
    i103 = data.mappings.item_id_to_index[103]
    i104 = data.mappings.item_id_to_index[104]
    i105 = data.mappings.item_id_to_index[105]

    assert data.user_histories_by_index[u10] == [i101, i102, i103, i104, i105]

    val_by_user = {u: (hist, tgt) for u, hist, tgt in data.val_examples}
    test_by_user = {u: (hist, tgt) for u, hist, tgt in data.test_examples}
    assert val_by_user[u10] == ([i101, i102, i103], i104)
    assert test_by_user[u10] == ([i102, i103, i104], i105)

    # Every mapped user has at least 1 training example and no val/test leakage.
    train_by_user: dict[int, list[tuple[list[int], int]]] = {}
    for u, hist, tgt in data.train_examples:
        train_by_user.setdefault(u, []).append((hist, tgt))
    assert set(train_by_user.keys()) == set(data.mappings.user_id_to_index.values())
    assert train_by_user[u10] == [([i101], i102), ([i101, i102], i103)]


def test_prepare_data_deterministic_timestamp_ties(tmp_path: Path) -> None:
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    dir_a.mkdir()
    dir_b.mkdir()

    movies = [(i, f"Movie {i}", "Drama") for i in range(1, 6)]
    ratings_a = [(1, item, 5.0, 100) for item in [5, 2, 4, 1, 3]]
    ratings_b = [(1, item, 5.0, 100) for item in [1, 3, 2, 5, 4]]

    _write_csv_dataset(dir_a, ratings_a, movies)
    _write_csv_dataset(dir_b, ratings_b, movies)

    data_a = prepare_data(dir_a)
    data_b = prepare_data(dir_b)

    assert data_a.user_histories_by_index == data_b.user_histories_by_index
    assert data_a.train_examples == data_b.train_examples
    assert data_a.val_examples == data_b.val_examples
    assert data_a.test_examples == data_b.test_examples


def test_prepare_data_csv_without_genres_column(tmp_path: Path) -> None:
    ratings = [(1, i, 5.0, i * 10) for i in range(1, 6)]
    movies = [(i, f"Movie {i}") for i in range(1, 6)]
    _write_csv_dataset(tmp_path, ratings, movies, include_genres=False)

    data = prepare_data(tmp_path)
    assert data.genre_names == []
    assert all(g == [] for g in data.item_genre_ids_by_index)


def test_prepare_data_validates_arguments(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="min_user_interactions"):
        prepare_data(tmp_path, min_user_interactions=2)
    with pytest.raises(ValueError, match="max_history_len"):
        prepare_data(tmp_path, max_history_len=0)


def test_download_movielens_100k_recovers_from_corrupt_zip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    zip_path = tmp_path / "ml-100k.zip"
    zip_path.write_bytes(b"corrupt-zip-data")

    def fake_download(url: str, dest: Path, *, timeout: int = 60) -> None:
        with zipfile.ZipFile(dest, "w") as zf:
            zf.writestr("ml-100k/u.data", "1\t1\t5\t100\n")
            zf.writestr("ml-100k/u.item", "1|Toy Story|01-Jan-1995||http://x|" + "|".join(["0"] * 19) + "\n")

    monkeypatch.setattr("two_tower_recsys.data._download_file", fake_download)
    extract_dir = download_movielens_100k(tmp_path)

    assert (extract_dir / "u.data").exists()
    assert (extract_dir / "u.item").exists()


def test_collate_examples_padding() -> None:
    user_idx, histories, lengths, targets = collate_examples(
        [(0, [1, 2], 3), (1, [4], 5)],
        pad_item_index=99,
    )
    assert torch.equal(user_idx, torch.tensor([0, 1]))
    assert torch.equal(lengths, torch.tensor([2, 1]))
    assert torch.equal(targets, torch.tensor([3, 5]))
    assert torch.equal(histories, torch.tensor([[1, 2], [4, 99]]))


def test_prepare_data_tracks_negative_ratings_in_user_seen(tmp_path: Path) -> None:
    ratings = [
        # User 10 likes 101..104 and dislikes active item 105 (rated 1.0)
        (10, 101, 5.0, 10),
        (10, 102, 5.0, 20),
        (10, 103, 5.0, 30),
        (10, 104, 5.0, 40),
        (10, 105, 1.0, 50),
        # User 20 likes 101, 102, 103, 105 so item 105 is in active catalog
        (20, 101, 5.0, 15),
        (20, 102, 5.0, 25),
        (20, 103, 5.0, 35),
        (20, 105, 5.0, 45),
    ]
    movies = [(i, f"Movie {i}", "Drama") for i in range(101, 106)]
    _write_csv_dataset(tmp_path, ratings, movies)

    data = prepare_data(tmp_path, min_rating=4.0)
    u10 = data.mappings.user_id_to_index[10]
    i105 = data.mappings.item_id_to_index[105]

    assert i105 not in data.user_histories_by_index[u10]
    assert data.user_seen_by_index is not None
    assert i105 in data.user_seen_by_index[u10]

    art_dir = tmp_path / "artifacts"
    write_data_artifacts(art_dir, data)
    loaded_seen = read_user_seen_items(art_dir, fallback={})
    assert loaded_seen[u10] == data.user_seen_by_index[u10]


def test_compute_item_log_probabilities_smoothed() -> None:
    examples = [(0, [0], 0), (0, [0], 0), (1, [1], 1)]
    log_q = compute_item_log_probabilities(examples, num_items=3)
    assert log_q.shape == (3,)
    assert torch.isfinite(log_q).all()
    assert (log_q <= 0.0).all()
    # Item 0 count=3 > item 1 count=2 > unobserved item 2 count=1
    assert log_q[0] > log_q[1] > log_q[2]
    assert compute_item_log_probabilities([], num_items=0).numel() == 0
