from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class TwoTowerConfig:
    num_users: int
    num_items: int
    num_genres: int
    embedding_dim: int = 64
    max_history_len: int = 50
    transformer_layers: int = 2
    transformer_heads: int = 4
    transformer_ff_multiplier: int = 4
    dropout: float = 0.1
    temperature: float = 0.07
    history_pooling: str = "mean"
    causal_history: bool = False
    recency_positional: bool = True
    norm_first: bool = True
    user_id_dropout: float = 0.1
    loss_mode: str = "symmetric"
    mask_collisions: bool = True
    logq_correction: bool = False

    def __post_init__(self) -> None:
        if self.embedding_dim <= 0:
            raise ValueError(f"embedding_dim must be positive, got {self.embedding_dim}")
        if self.max_history_len <= 0:
            raise ValueError(f"max_history_len must be positive, got {self.max_history_len}")
        if self.transformer_layers <= 0:
            raise ValueError(f"transformer_layers must be positive, got {self.transformer_layers}")
        if self.transformer_heads <= 0 or self.embedding_dim % self.transformer_heads != 0:
            raise ValueError(
                f"embedding_dim ({self.embedding_dim}) must be divisible by transformer_heads ({self.transformer_heads})"
            )
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout}")
        if self.temperature <= 0:
            raise ValueError(f"temperature must be positive, got {self.temperature}")
        if self.history_pooling not in {"mean", "last", "attn"}:
            raise ValueError(
                f"history_pooling must be one of {{'mean', 'last', 'attn'}}, got {self.history_pooling!r}"
            )
        if not 0.0 <= self.user_id_dropout < 1.0:
            raise ValueError(f"user_id_dropout must be in [0, 1), got {self.user_id_dropout}")
        if self.loss_mode not in {"symmetric", "asymmetric"}:
            raise ValueError(
                f"loss_mode must be one of {{'symmetric', 'asymmetric'}}, got {self.loss_mode!r}"
            )


class TwoTowerModel(nn.Module):
    def __init__(
        self,
        config: TwoTowerConfig,
        *,
        pad_item_index: int,
        item_genre_ids_by_index: list[list[int]] | None = None,
    ) -> None:
        super().__init__()

        self.config = config
        self.pad_item_index = int(pad_item_index)
        self.oov_user_index = int(config.num_users)

        # Extra slot at index num_users holds the anonymous / OOV user embedding for cold-start queries.
        self.user_id_embedding = nn.Embedding(config.num_users + 1, config.embedding_dim)
        self.item_id_embedding = nn.Embedding(config.num_items + 1, config.embedding_dim, padding_idx=self.pad_item_index)

        self.pad_genre_index = config.num_genres
        self.genre_embedding = nn.Embedding(config.num_genres + 1, config.embedding_dim, padding_idx=self.pad_genre_index)

        if item_genre_ids_by_index is None:
            item_genre_ids_by_index = [[] for _ in range(config.num_items)]

        max_g = max((len(x) for x in item_genre_ids_by_index), default=0)
        max_g = max(max_g, 1)

        item_genres = torch.full((config.num_items + 1, max_g), self.pad_genre_index, dtype=torch.long)
        for item_idx in range(config.num_items):
            g = item_genre_ids_by_index[item_idx] if item_idx < len(item_genre_ids_by_index) else []
            if not g:
                continue
            gg = torch.tensor(g[:max_g], dtype=torch.long)
            item_genres[item_idx, : gg.numel()] = gg
        item_genres[self.pad_item_index, :] = self.pad_genre_index

        self.register_buffer("item_genres", item_genres, persistent=True)

        self.history_pos_embedding = nn.Embedding(config.max_history_len, config.embedding_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=config.embedding_dim,
            nhead=config.transformer_heads,
            dim_feedforward=config.embedding_dim * config.transformer_ff_multiplier,
            dropout=config.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=config.norm_first,
        )
        self.history_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=config.transformer_layers,
            enable_nested_tensor=False,
        )

        self.history_attn: nn.Linear | None = (
            nn.Linear(config.embedding_dim, 1) if config.history_pooling == "attn" else None
        )

        self.user_mlp = nn.Sequential(
            nn.Linear(config.embedding_dim * 2, config.embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.embedding_dim),
        )

        self.item_mlp = nn.Sequential(
            nn.Linear(config.embedding_dim, config.embedding_dim),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.embedding_dim, config.embedding_dim),
        )

        self.log_temperature = nn.Parameter(torch.tensor(math.log(config.temperature), dtype=torch.float32))
        self.register_buffer("item_log_q", torch.zeros(config.num_items, dtype=torch.float32), persistent=True)

    def set_item_log_q(self, log_q: torch.Tensor) -> None:
        if log_q.shape != (self.config.num_items,):
            raise ValueError(
                f"Expected item_log_q shape ({self.config.num_items},), got {tuple(log_q.shape)}"
            )
        self.item_log_q.copy_(log_q.to(device=self.item_log_q.device, dtype=self.item_log_q.dtype))

    @classmethod
    def from_checkpoint(
        cls,
        ckpt: dict[str, object],
        *,
        device: str = "cpu",
        item_genre_ids_by_index: list[list[int]] | None = None,
    ) -> TwoTowerModel:
        cfg_dict = dict(ckpt["config"])  # type: ignore[arg-type]
        cfg = TwoTowerConfig(**cfg_dict)
        state_dict = dict(ckpt["model_state_dict"])  # type: ignore[arg-type]
        model = cls(
            cfg,
            pad_item_index=int(ckpt["pad_item_index"]),  # type: ignore[arg-type]
            item_genre_ids_by_index=item_genre_ids_by_index,
        ).to(device)
        if "item_genres" in state_dict and state_dict["item_genres"].shape != model.item_genres.shape:
            model.register_buffer(
                "item_genres",
                state_dict["item_genres"].to(device=device, dtype=torch.long),
                persistent=True,
            )
        model.load_state_dict(state_dict, strict=True)
        return model

    def _item_base_embedding(self, item_ids: torch.Tensor) -> torch.Tensor:
        id_emb = self.item_id_embedding(item_ids)
        genre_ids = self.item_genres[item_ids]
        g_emb = self.genre_embedding(genre_ids).sum(dim=-2)
        return id_emb + g_emb

    def encode_items(self, item_ids: torch.Tensor) -> torch.Tensor:
        x = self._item_base_embedding(item_ids)
        x = self.item_mlp(x)
        return torch.nn.functional.normalize(x, dim=-1)

    def _pool_history(
        self,
        enc: torch.Tensor,
        key_padding_mask: torch.Tensor,
        valid_lengths: torch.Tensor,
        all_padded: torch.Tensor,
    ) -> torch.Tensor:
        if self.config.history_pooling == "mean":
            valid = (~key_padding_mask).float().unsqueeze(-1)
            denom = valid.sum(dim=1).clamp_min(1.0)
            return (enc * valid).sum(dim=1) / denom

        if self.config.history_pooling == "last":
            bsz, seq_len, _ = enc.shape
            positions = torch.arange(seq_len, device=enc.device).unsqueeze(0).expand(bsz, seq_len)
            last_idx = positions.masked_fill(key_padding_mask, 0).max(dim=1).values
            pooled = enc[torch.arange(bsz, device=enc.device), last_idx]
            return pooled * (valid_lengths > 0).float().unsqueeze(-1)

        assert self.history_attn is not None
        attn_logits = self.history_attn(enc).squeeze(-1)
        attn_logits = attn_logits.masked_fill(key_padding_mask, float("-inf"))
        if all_padded.any():
            attn_logits = attn_logits.clone()
            attn_logits[all_padded, 0] = 0.0
        attn_weights = torch.softmax(attn_logits, dim=1).unsqueeze(-1)
        pooled = (enc * attn_weights).sum(dim=1)
        return pooled * (valid_lengths > 0).float().unsqueeze(-1)

    def encode_users(
        self,
        user_ids: torch.Tensor,
        histories: torch.Tensor,
        history_lengths: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, seq_len = histories.shape
        if self.training and self.config.user_id_dropout > 0.0:
            drop_mask = torch.rand(user_ids.shape, device=user_ids.device) < self.config.user_id_dropout
            effective_user_ids = torch.where(drop_mask, self.oov_user_index, user_ids)
        else:
            effective_user_ids = user_ids

        uid = self.user_id_embedding(effective_user_ids)
        if seq_len == 0:
            pooled = torch.zeros_like(uid)
            x = torch.cat([uid, pooled], dim=-1)
            x = self.user_mlp(x)
            return torch.nn.functional.normalize(x, dim=-1)

        if seq_len > self.config.max_history_len:
            raise ValueError(
                f"Sequence length ({seq_len}) exceeds max_history_len ({self.config.max_history_len})"
            )

        key_padding_mask = histories.eq(self.pad_item_index)
        valid_lengths = (~key_padding_mask).sum(dim=1)
        positions = torch.arange(seq_len, device=histories.device).unsqueeze(0).expand(bsz, seq_len)
        if self.config.recency_positional:
            pos = (valid_lengths.unsqueeze(1) - 1 - positions).clamp(
                min=0, max=self.config.max_history_len - 1
            )
        else:
            pos = positions

        hist_emb = self._item_base_embedding(histories) + self.history_pos_embedding(pos)
        hist_emb = hist_emb.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)

        attn_mask: torch.Tensor | None = None
        if self.config.causal_history:
            attn_mask = torch.triu(
                torch.ones((seq_len, seq_len), device=histories.device, dtype=torch.bool),
                diagonal=1,
            )

        all_padded = key_padding_mask.all(dim=1)
        if all_padded.any():
            # MultiheadAttention emits NaNs if an entire row of src_key_padding_mask is True.
            safe_mask = key_padding_mask.clone()
            safe_mask[all_padded, 0] = False
            enc = self.history_encoder(hist_emb, mask=attn_mask, src_key_padding_mask=safe_mask)
        else:
            enc = self.history_encoder(hist_emb, mask=attn_mask, src_key_padding_mask=key_padding_mask)

        pooled = self._pool_history(enc, key_padding_mask, valid_lengths, all_padded)

        x = torch.cat([uid, pooled], dim=-1)
        x = self.user_mlp(x)
        return torch.nn.functional.normalize(x, dim=-1)

    def temperature(self) -> torch.Tensor:
        return torch.exp(self.log_temperature).clamp(min=1e-4, max=10.0)

    def in_batch_softmax_loss(
        self,
        user_vecs: torch.Tensor,
        item_vecs: torch.Tensor,
        target_item_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        logits = (user_vecs @ item_vecs.T) / self.temperature()
        bsz = logits.shape[0]
        targets = torch.arange(bsz, device=logits.device)

        logits_ui = logits
        if self.config.logq_correction and target_item_ids is not None:
            logits_ui = logits_ui - self.item_log_q[target_item_ids].unsqueeze(0)

        collision_mask: torch.Tensor | None = None
        if self.config.mask_collisions and target_item_ids is not None:
            same_item = target_item_ids.unsqueeze(0).eq(target_item_ids.unsqueeze(1))
            collision_mask = same_item & ~torch.eye(bsz, dtype=torch.bool, device=logits.device)
            logits_ui = logits_ui.masked_fill(collision_mask, float("-inf"))

        loss_ui = torch.nn.functional.cross_entropy(logits_ui, targets)
        if self.config.loss_mode == "asymmetric":
            return loss_ui

        logits_iu = logits.T
        if collision_mask is not None:
            logits_iu = logits_iu.masked_fill(collision_mask, float("-inf"))
        loss_iu = torch.nn.functional.cross_entropy(logits_iu, targets)
        return 0.5 * (loss_ui + loss_iu)
