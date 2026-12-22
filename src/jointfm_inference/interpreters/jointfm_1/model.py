# Copyright 2026 DataRobot, Inc. and its affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""The JointFM 1 network: tokens, factored encoder, pooling, Student-t head."""

from __future__ import annotations

import math
from typing import Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor

from jointfm_inference.interface.timing import ENCODER_STAGE, POOL_HEAD_STAGE, CudaTimer
from jointfm_inference.interpreters.jointfm_1.config import JointFMConfig
from jointfm_inference.interpreters.jointfm_1.encoder import FactoredEncoder
from jointfm_inference.interpreters.jointfm_1.head import (
    AUTO_STANDARDIZATION_CENTER_KEY,
    AUTO_STANDARDIZATION_SCALE_KEY,
    StudentTHead,
)
from jointfm_inference.interpreters.jointfm_1.history_correlation import (
    row_change_correlation,
)
from jointfm_inference.interpreters.jointfm_1.input_scale import input_scale
from jointfm_inference.interpreters.jointfm_1.marginals import attach_column_anchors
from jointfm_inference.interpreters.jointfm_1.pooling import _PMA
from jointfm_inference.interpreters.jointfm_1.tail_map import (
    TAIL_LOWER_KEY,
    TAIL_UPPER_KEY,
)

PAST_TOKEN_TYPE = 0
QUERY_TOKEN_TYPE = 1
TOKEN_TYPES = 2


class SinusoidalPosition(nn.Module):
    """Fixed sinusoidal position table (Vaswani et al., 2017, arXiv:1706.03762)."""

    def __init__(self, dim: int, max_len: int, base_freq: float):
        """Build the ``(max_len, dim)`` table."""
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"SinusoidalPosition requires an even dim, got {dim}")
        pe = torch.zeros(max_len, dim)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, dim, 2) * (-math.log(base_freq) / dim))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        # Deterministic, so it stays out of checkpoints.
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, idx: Tensor) -> Tensor:
        """Gather the rows at ``idx``."""
        return self.pe[idx]  # ty: ignore[not-subscriptable]


class JointFM(nn.Module):
    """Joint forecaster over a ``(time, column)`` token grid.

    The history ``(B, T, D)`` is standardized per column by its last value and
    its standard deviation, and every cell becomes one token. For each queried
    horizon and column a query token is appended on the time axis, at position
    ``origin + 1 + horizon`` of the history's own time table. The factored
    encoder reads history and query rows together; each horizon's column
    tokens are pooled, and the Student-t head decodes the joint distribution
    of all columns at every queried horizon in one pass. Emitted locations and
    scales are mapped back to data space.

    No parameter is indexed by a column's position: a token carries its value,
    time, and token type, and the encoder joins a column's tokens by their
    place on that column's time axis. Permuting the history's columns therefore
    permutes every per-column output and leaves the mixture logits and degrees
    of freedom unchanged; the column capacity only bounds the padding of the
    head's per-column outputs.
    """

    def __init__(self, cfg: JointFMConfig):
        """Build the network for ``cfg``."""
        super().__init__()
        self.cfg = cfg
        self.D = cfg.column_capacity
        self.value_embed = nn.Linear(1, cfg.d_value)
        self.token_type_embed = nn.Embedding(TOKEN_TYPES, cfg.d_model)
        self.time_embed = SinusoidalPosition(
            cfg.d_model,
            cfg.max_time_ctx + cfg.max_time_fut,
            base_freq=cfg.time_freq_base,
        )
        self.horizon_embed = SinusoidalPosition(
            cfg.d_model, cfg.max_time_fut, base_freq=cfg.horizon_freq_base
        )
        self.combine = nn.Linear(cfg.d_value, cfg.d_model)
        self.encoder = FactoredEncoder(
            num_layers=cfg.num_layers,
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            dim_feedforward=cfg.dim_feedforward,
            layer_norm_eps=cfg.layer_norm_eps,
            time_blocks=cfg.attention_time_blocks,
            row_blocks=cfg.attention_row_blocks,
            cnn_kernel_size=cfg.attention_cnn_kernel_size,
            cnn_first_layers=cfg.attention_cnn_first_layers,
        )
        self.horizon_pool_set = _PMA(
            d_model=cfg.d_model,
            nhead=cfg.pooling_nhead,
            num_seeds=cfg.pooling_seeds,
            num_layers=cfg.pooling_layers,
            dim_feedforward=None,
            layer_norm_eps=cfg.layer_norm_eps,
        )
        self.head = StudentTHead(
            d_model=cfg.d_model,
            D=self.D,
            K=cfg.n_mixtures,
            trunk_layers=cfg.head_trunk_layers,
            trunk_hidden=(
                cfg.head_trunk_hidden
                if cfg.head_trunk_hidden is not None
                else cfg.d_model
            ),
            covariance_rank=cfg.covariance_rank,
            min_df=cfg.head_min_df,
            min_scale=cfg.head_min_scale,
            tail_parameter_bounds=(
                (cfg.head_tail_parameter_min, cfg.head_tail_parameter_max)
                if cfg.head_tail_parameter_min is not None
                and cfg.head_tail_parameter_max is not None
                else None
            ),
            history_correlation=cfg.head_history_correlation,
        )

    def _history_tokens(self, past: Tensor, time_indices: Tensor) -> Tensor:
        """Return ``(B, T * D, d_model)`` time-major tokens of the standardized history.

        The value is embedded in the embedding weights' precision under every
        model precision, so the tokens are the same in a reduced-precision
        forward as in a float32 one.
        """
        batch_size, T_ctx, active_dim = past.shape
        device = past.device
        time_idx = time_indices.view(1, T_ctx, 1).expand(batch_size, T_ctx, active_dim)
        token_type = self.token_type_embed(
            torch.full((1,), PAST_TOKEN_TYPE, device=device, dtype=torch.long)
        ).view(1, 1, 1, -1)
        # In the weights' precision whatever the model precision: autocast
        # would round each value to the reduced dtype's significant bits (8
        # for bf16) ahead of the embedding, which merges neighboring rows of a
        # smooth column.
        values = past.unsqueeze(-1).to(dtype=self.value_embed.weight.dtype)
        with torch.autocast(device_type=device.type, enabled=False):
            value_tokens = self.combine(self.value_embed(values))
        tokens = value_tokens + self.time_embed(time_idx) + token_type
        return tokens.view(batch_size, T_ctx * active_dim, self.cfg.d_model)

    def _query_tokens(
        self, horizons: Tensor, origin_index: Tensor, active_dim: int
    ) -> Tensor:
        """Return ``(1, H * D_active, d_model)`` horizon-major query tokens.

        A query token sums the horizon and query-type embeddings and the time
        embedding at ``origin_index + 1 + horizon``, so the queries of one
        horizon are identical across columns: the query of column ``d`` takes
        its column's identity only from sitting on column ``d``'s time axis,
        where the encoder's time attention joins it to that column's history.
        """
        horizon_count = horizons.shape[0]
        device = horizons.device
        hz_emb = self.horizon_embed(horizons)
        if self.cfg.horizon_embed_scale != 1.0:
            hz_emb = hz_emb * self.cfg.horizon_embed_scale
        token_type = self.token_type_embed(
            torch.full((1,), QUERY_TOKEN_TYPE, device=device, dtype=torch.long)
        )
        tokens = (
            (hz_emb + token_type)
            .view(1, horizon_count, 1, -1)
            .expand(1, horizon_count, active_dim, -1)
        )
        time_emb = self.time_embed(horizons + (origin_index + 1)).view(
            1, horizon_count, 1, -1
        )
        tokens = tokens.reshape(1, horizon_count * active_dim, self.cfg.d_model)
        return tokens + time_emb.expand(1, horizon_count, active_dim, -1).reshape(
            1, horizon_count * active_dim, self.cfg.d_model
        )

    def _pool_horizons(self, column_tokens: Tensor) -> Tensor:
        """Pool ``(B, H, D_active, d_model)`` column tokens to ``(B, H, d_model)``."""
        batch_size, horizon_count, active_dim, hidden = column_tokens.shape
        pooled = self.horizon_pool_set(
            column_tokens.reshape(batch_size * horizon_count, active_dim, hidden)
        ).mean(dim=1)
        return pooled.reshape(batch_size, horizon_count, hidden)

    def forward(
        self,
        past: Tensor,
        horizons: Tensor,
        past_time_indices: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        """Return the head's parameters for every queried horizon.

        Args:
            past: ``(B, T, D_active)`` history, ``1 <= D_active <= capacity``.
            horizons: ``(H,)`` zero-based forecast step indices.
            past_time_indices: ``(T,)`` grid positions of the history rows;
                ``None`` means ``0 .. T-1``.

        Returns:
            The head's parameters (means and covariances in data space) plus
            the standardization center and scale under
            ``AUTO_STANDARDIZATION_CENTER_KEY`` and ``..._SCALE_KEY``. A head
            with a per-column tail map adds its tail parameters and the map's
            anchors, computed from the data-space mixture, over the
            ``D_active`` columns.

        Raises:
            ValueError: On malformed shapes, or a column whose history
                defines no scale (``input_scale``).
        """
        batch_size, T_ctx, active_dim = past.shape
        if not 1 <= active_dim <= self.D:
            raise ValueError(
                f"the history carries {active_dim} columns; the capacity is {self.D}"
            )
        if past_time_indices is None:
            past_time_indices = torch.arange(T_ctx, device=past.device)
        if past_time_indices.dim() != 1 or past_time_indices.shape[0] != T_ctx:
            raise ValueError("past_time_indices must have shape (T,)")
        past_time_indices = past_time_indices.to(past.device)

        with CudaTimer(ENCODER_STAGE, past.device):
            center, scale = input_scale(past)
            standardized = (past - center) / scale
            history = self._history_tokens(standardized, past_time_indices)
            horizon_count = horizons.shape[0]
            queries = self._query_tokens(horizons, past_time_indices[-1], active_dim)
            encoded = self.encoder(
                torch.cat([history, queries.expand(batch_size, -1, -1)], dim=1),
                T_ctx=T_ctx,
                D=active_dim,
                query_rows=horizon_count,
            )

        with CudaTimer(POOL_HEAD_STAGE, past.device):
            column_tokens = encoded[:, history.shape[1] :, :].reshape(
                batch_size, horizon_count, active_dim, self.cfg.d_model
            )
            params = self.head(
                self._pool_horizons(column_tokens),
                column_tokens=column_tokens,
                history_correlation=(
                    row_change_correlation(standardized)
                    if self.cfg.has_history_correlation
                    else None
                ),
            )

            out = dict(params)
            out["means"] = (
                center.unsqueeze(2)
                + scale.unsqueeze(2) * params["means"][..., :active_dim]
            )
            out["lowrank_diag"] = (
                params["lowrank_diag"][..., :active_dim] * scale.unsqueeze(2) ** 2
            )
            out["lowrank_U"] = params["lowrank_U"][
                ..., :active_dim, :
            ] * scale.unsqueeze(2).unsqueeze(-1)
            if self.cfg.has_tail_map:
                # Tail parameters are scale-free, so destandardizing leaves
                # them alone; the anchors belong to the data-unit mixture.
                for tail_key in (TAIL_UPPER_KEY, TAIL_LOWER_KEY):
                    out[tail_key] = params[tail_key][..., :active_dim]
                out = attach_column_anchors(out)
            out[AUTO_STANDARDIZATION_CENTER_KEY] = center
            out[AUTO_STANDARDIZATION_SCALE_KEY] = scale
            return out


__all__ = ["JointFM", "SinusoidalPosition"]
