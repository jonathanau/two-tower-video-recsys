from __future__ import annotations

import argparse
from pathlib import Path

from two_tower_recsys.data import download_movielens_100k
from two_tower_recsys.retrieval import TwoTowerRecommender
from two_tower_recsys.train import train_two_tower


def _default_artifacts_dir(data_dir: Path) -> Path:
    return Path(data_dir) / "artifacts"


def _cmd_train(args: argparse.Namespace) -> None:
    data_dir = Path(args.data_dir)
    if args.download_movielens:
        download_movielens_100k(data_dir)

    artifacts_dir = Path(args.artifacts_dir) if args.artifacts_dir else _default_artifacts_dir(data_dir)

    metrics = train_two_tower(
        data_dir=data_dir,
        artifacts_dir=artifacts_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        embedding_dim=args.embedding_dim,
        max_history_len=args.max_history_len,
        min_rating=args.min_rating,
        min_user_interactions=args.min_user_interactions,
        transformer_layers=args.transformer_layers,
        transformer_heads=args.transformer_heads,
        dropout=args.dropout,
        temperature=args.temperature,
        history_pooling=args.history_pooling,
        causal_history=args.causal_history,
        recency_positional=args.recency_positional,
        norm_first=args.norm_first,
        user_id_dropout=args.user_id_dropout,
        loss_mode=args.loss_mode,
        mask_collisions=args.mask_collisions,
        logq_correction=args.logq_correction,
        hnsw_m=args.hnsw_m,
        hnsw_ef_construction=args.hnsw_ef_construction,
        hnsw_ef=args.hnsw_ef,
        lr=args.lr,
        weight_decay=args.weight_decay,
        seed=args.seed,
        device=args.device,
        k_eval=args.k_eval,
    )
    print(
        f"test_recall@{args.k_eval}={metrics['recall']:.4f}  "
        f"test_mrr@{args.k_eval}={metrics['mrr']:.4f}  "
        f"test_ndcg@{args.k_eval}={metrics['ndcg']:.4f}  "
        f"coverage={metrics['coverage']:.4f}  "
        f"ann_overlap@{args.k_eval}={metrics['ann_exact_overlap']:.4f}"
    )


def _parse_history_items(raw: str) -> list[int]:
    parts = [part.strip() for part in raw.split(",") if part.strip()]
    if not parts:
        raise ValueError("empty history items")
    return [int(part) for part in parts]


def _cmd_recommend(args: argparse.Namespace) -> None:
    artifacts_dir = (
        Path(args.artifacts_dir)
        if args.artifacts_dir
        else _default_artifacts_dir(Path(args.data_dir))
    )

    rec = TwoTowerRecommender(artifacts_dir=artifacts_dir, device=args.device)
    if args.history_items is not None:
        results = rec.recommend_from_history(
            raw_item_ids=args.parsed_history_items,
            k=int(args.k),
            max_history_len=args.max_history_len,
            exclude_seen=bool(args.exclude_seen),
        )
    else:
        results = rec.recommend(
            raw_user_id=int(args.user_id),
            k=int(args.k),
            max_history_len=args.max_history_len,
            exclude_seen=bool(args.exclude_seen),
        )

    for rank, (raw_item_id, title, score) in enumerate(results, start=1):
        print(f"{rank:>2}. item_id={raw_item_id}  score={score:.4f}  title={title}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="two-tower")
    sub = p.add_subparsers(dest="command", required=True)

    p_train = sub.add_parser("train")
    p_train.add_argument("--data-dir", type=str, required=True)
    p_train.add_argument("--artifacts-dir", type=str, default=None)
    p_train.add_argument("--download-movielens", action="store_true")
    p_train.add_argument("--epochs", type=int, default=5)
    p_train.add_argument("--batch-size", type=int, default=256)
    p_train.add_argument("--embedding-dim", type=int, default=64)
    p_train.add_argument("--max-history-len", type=int, default=50)
    p_train.add_argument("--min-rating", type=float, default=4.0)
    p_train.add_argument("--min-user-interactions", type=int, default=4)
    p_train.add_argument("--transformer-layers", type=int, default=2)
    p_train.add_argument("--transformer-heads", type=int, default=4)
    p_train.add_argument("--dropout", type=float, default=0.1)
    p_train.add_argument("--temperature", type=float, default=0.07)
    p_train.add_argument("--history-pooling", type=str, choices=["mean", "last", "attn"], default="mean")
    p_train.add_argument("--causal-history", action="store_true")
    p_train.add_argument("--recency-positional", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--norm-first", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--user-id-dropout", type=float, default=0.1)
    p_train.add_argument("--loss-mode", type=str, choices=["symmetric", "asymmetric"], default="symmetric")
    p_train.add_argument("--mask-collisions", action=argparse.BooleanOptionalAction, default=True)
    p_train.add_argument("--logq-correction", action="store_true")
    p_train.add_argument("--hnsw-m", type=int, default=16)
    p_train.add_argument("--hnsw-ef-construction", type=int, default=200)
    p_train.add_argument("--hnsw-ef", type=int, default=50)
    p_train.add_argument("--lr", type=float, default=1e-3)
    p_train.add_argument("--weight-decay", type=float, default=1e-4)
    p_train.add_argument("--seed", type=int, default=42)
    p_train.add_argument("--device", type=str, default="cpu")
    p_train.add_argument("--k-eval", type=int, default=10)
    p_train.set_defaults(func=_cmd_train)

    p_rec = sub.add_parser("recommend")
    p_rec.add_argument("--data-dir", type=str, default=None)
    p_rec.add_argument("--artifacts-dir", type=str, default=None)
    p_rec.add_argument("--user-id", type=int, default=None)
    p_rec.add_argument("--history-items", type=str, default=None)
    p_rec.add_argument("--k", type=int, default=10)
    p_rec.add_argument("--max-history-len", type=int, default=None)
    p_rec.add_argument("--exclude-seen", action="store_true")
    p_rec.add_argument("--device", type=str, default="cpu")
    p_rec.set_defaults(func=_cmd_recommend)

    return p


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "recommend":
        if args.data_dir is None and args.artifacts_dir is None:
            parser.error("recommend requires either --data-dir or --artifacts-dir")
        if (args.user_id is None) == (args.history_items is None):
            parser.error("recommend requires exactly one of --user-id or --history-items")
        if args.history_items is not None:
            try:
                args.parsed_history_items = _parse_history_items(args.history_items)
            except ValueError:
                parser.error("--history-items must be a comma-separated list of integer item IDs")
    args.func(args)


if __name__ == "__main__":
    main()
