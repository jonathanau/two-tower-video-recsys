# Two-Tower Video Recommender (Retrieval)

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](./LICENSE)

Minimal, research-oriented implementation of a **two-tower retrieval model** with:

- **Sequential user modeling** via a Transformer encoder over watch history
- **Lightweight content features** via MovieLens genre embeddings on the item side
- **In-batch softmax / contrastive learning** objective with a learnable temperature
- **ANN retrieval** via HNSW (`hnswlib`) for fast top-K recommendation
- **Retrieval evaluation** (exact brute-force + HNSW parity) with Recall@K, MRR@K, NDCG@K, and catalog coverage

This repository is intentionally small and readable, meant for rapid iteration and ablations.

## Problem setup

- **Task**: next-item prediction (retrieval) from implicit feedback derived from ratings.
- **Dataset**: MovieLens 100K by default (auto-downloaded), or MovieLens-style CSVs (`ratings.csv` / `movies.csv`).
- **Implicit signal**: interactions filtered to `rating >= min_rating` (default `4.0`), keeping users with at least `min_user_interactions` positives (default `4`).
- **Per-user temporal split** (by timestamp):
  - **Train**: all but last 2 interactions
  - **Validation**: 2nd-to-last item, conditioned on train history
  - **Test**: last item, conditioned on history up to the penultimate item

The training set is expanded into prefix/next-item examples: for each user sequence `(i1, i2, ..., in)` we create pairs `([i1..i_{t-1}], i_t)` for `t >= 2` (truncated to `max_history_len`).

## Model

The model learns normalized embeddings `u` (user/context) and `v` (item), scored by dot product.

### Item tower

- **Item ID embedding**: `E_item(item_id)`
- **Genre embedding sum**: `sum_{g in genres(item)} E_genre(g)`
- **MLP projection**: 2-layer GELU MLP
- **Output**: L2-normalized item embedding `v = normalize(MLP(E_item + sum E_genre))`

### User tower

Inputs:

- **User ID embedding**: `E_user(user_id)` (including an anonymous/OOV slot trained via `user_id_dropout` for cold-start histories)
- **History tokens**: item embeddings (same base embedding as item tower) + recency-aligned learned positional embeddings

Architecture:

- **TransformerEncoder** over the history sequence (`norm_first=True` by default, optional causal masking)
- **Sequence pooling**: masked mean pooling (default), last-item pooling (`last`), or learned attention pooling (`attn`)
- **Concatenate** pooled history + user-id embedding
- **MLP projection**: 2-layer GELU MLP
- **Output**: L2-normalized user/context embedding `u`

Default hyperparameters (see `TwoTowerConfig`):

- **Embedding dim**: 64
- **Transformer layers/heads**: 2 layers, 4 heads
- **Dropout**: 0.1 (`user_id_dropout`: 0.1)
- **Temperature**: initialized to 0.07 and learned

## Training objective (in-batch softmax)

For a batch of size `B`, we encode user contexts `{u_i}` and their positive target items `{v_i}`.

Let `S_{ij} = (u_i · v_j) / τ` where `τ` is a learned temperature.

By default we optimize the collision-masked symmetric in-batch cross-entropy (where duplicate targets inside a batch are masked out of the negative set rather than penalized):

- `L = 0.5 * (CE(S, diag) + CE(S^T, diag))`

Ablation flags also support asymmetric user-to-item loss (`--loss-mode asymmetric`) and Laplace-smoothed logQ sampling-bias correction (`--logq-correction`).

## Evaluation

For each validation/test example:

- **Candidate set**: all items in the dataset (`exact` / brute-force scoring), plus HNSW ANN parity evaluation on test (`ann_recall`, `ann_mrr`, `ann_ndcg`, `ann_coverage`, `ann_exact_overlap`)
- **Seen-item masking**: items present in the user's prior history are removed from the candidate set
- **Metrics**:
  - **Recall@K**: hit-rate of the held-out target in the top-K list
  - **MRR@K**: reciprocal rank of the target if present in top-K (0 otherwise)
  - **NDCG@K**: normalized discounted cumulative gain at K
  - **Coverage**: fraction of catalog items surfaced across test top-K recommendations

Evaluation is implemented in `two_tower_recsys.train.evaluate_retrieval`, `two_tower_recsys.train.evaluate_recall_mrr`, and `two_tower_recsys.train.evaluate_ann_parity`.

Recommendations produced by `two_tower_recsys.retrieval.TwoTowerRecommender` use an HNSW ANN index
(when available) and fall back to brute-force scoring if the index artifact is missing, and support cold-start inference via `recommend_from_history`.

## Artifacts

Training writes an `artifacts_dir` (default: `<data_dir>/artifacts`) containing:

- **`model.pt`**: PyTorch checkpoint (`state_dict`, config, pad index)
- **`item_embeddings.npy`**: precomputed item embeddings for fast retrieval
- **`hnsw_index.bin`**: HNSW (`hnswlib`) ANN index over item embeddings
- **`hnsw_config.json`**: HNSW index and query parameters (`M`, `ef_construction`, `ef`)
- **`mappings.json`**: raw-id ↔ index mapping metadata + pad index
- **`items.json`**: titles, genre IDs, genre vocabulary
- **`user_histories.json`**: full positive user histories (by internal user index)
- **`user_seen_items.json`**: all interacted items (including ratings `< min_rating`) used for `--exclude-seen`
- **`train_log.jsonl`**: per-epoch training loss, temperature, and validation metrics
- **`test_metrics.json`**: final exact + ANN parity test metrics for the best-validation model

## Installation

### Python

`pyproject.toml` declares `requires-python = ">=3.10"`. In practice, **Python 3.10–3.12** is recommended for the smoothest PyTorch install.

### Option A: venv + pip

```bash
python -m venv .venv
source .venv/bin/activate

# If PyTorch install fails on your platform/Python version,
# install it first using the official instructions: https://pytorch.org/
pip install -r requirements.txt

pip install -e .
```

### Option B: conda (CPU example)

```bash
conda create -n two-tower python=3.11 -y
conda activate two-tower

conda install pytorch cpuonly -c pytorch -y
pip install -r requirements.txt --no-deps
pip install -e . --no-deps
```

## Quickstart

### 1) Train

```bash
two-tower train --data-dir ./data --download-movielens --epochs 5
```

Useful flags:

- **`--device`**: `cpu` (default) or `cuda`
- **`--min-rating`**: rating threshold for implicit positives
- **`--min-user-interactions`**: minimum positive interactions per user (default `4`)
- **`--max-history-len`**: truncation length for user histories
- **`--embedding-dim`**: embedding dimension
- **`--k-eval`**: K used for Recall@K / MRR@K / NDCG@K evaluation
- **`--loss-mode`**: `symmetric` (default) or `asymmetric`; pair with `--mask-collisions` / `--logq-correction`
- **`--history-pooling`**: `mean` (default), `last`, or `attn`; pair with `--causal-history` / `--recency-positional`
- **`--user-id-dropout`**: probability of substituting the OOV user embedding during training (default `0.1`)
- **`--hnsw-m` / `--hnsw-ef-construction` / `--hnsw-ef`**: HNSW build and query parameters

### 2) Retrieve recommendations

```bash
two-tower recommend --data-dir ./data --user-id 1 --k 10 --exclude-seen
```

You can also pass `--artifacts-dir` directly without `--data-dir`, or run cold-start retrieval from raw item IDs using `--history-items`:

```bash
two-tower recommend --artifacts-dir ./data/artifacts --user-id 1 --k 10 --exclude-seen
two-tower recommend --artifacts-dir ./data/artifacts --history-items 1,50,181 --k 10 --exclude-seen
```

### 3) Run tests

```bash
pip install -e ".[dev]"
pytest -v
```

## Project structure

```text
src/two_tower_recsys/
  cli.py        - command-line entry point (`two-tower`)
  data.py       - dataset download + preprocessing + artifact IO
  model.py      - two-tower architecture + in-batch softmax loss
  train.py      - training loop, HNSW index build, exact & ANN evaluation
  retrieval.py  - artifact loading + top-K / cold-start recommendation
  metrics.py    - Recall@K, MRR@K, NDCG@K, and catalog coverage
tests/          - unit and CLI integration test suite
```

## Notes for researchers / extensions

- **ANN retrieval**: implemented with HNSW (`hnswlib`); tune `--hnsw-m` / `--hnsw-ef-construction` / `--hnsw-ef` or swap to FAISS / ScaNN.
- **Negatives**: in-batch collision masking + optional logQ bias correction (`--logq-correction`); add sampled or hard negatives for larger catalogs.
- **User encoder**: switch between `mean`, `last`, and `attn` pooling, causal masking (`--causal-history`), or swap in a GRU.
- **Item features**: add text (titles) via a language model encoder; add multimodal features.
- **Evaluation protocol**: add multiple held-out items per user, item-popularity bias metrics, calibration, etc.

## References

- [Scaling Recommender Transformers to a Billion Parameters](https://towardsdatascience.com/scaling-recommender-transformers-to-a-billion-parameters/)
- [Towards Generalizable and Efficient Large-Scale Generative Recommenders](https://netflixtechblog.medium.com/towards-generalizable-and-efficient-large-scale-generative-recommenders-a7db648aa257)
- [Foundation Model for Personalized Recommendation](https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39)

