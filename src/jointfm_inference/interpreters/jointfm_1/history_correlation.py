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

"""The history correlation term of the Student-t head's component scale matrices.

Without the term a component's scale matrix is ``Sigma = diag(d) + U U^T``:
each column's own variance ``d_i`` and a low-rank factor ``U``. With it, a
share ``w_i`` of each column's own variance follows the correlation ``R`` of
the history's row changes instead of staying the column's own. With
``s = softplus(raw_diag)`` and the floor ``m`` (``min_scale``), so that
``d = s + m``:

    Sigma = diag(m + s * (1 - w)) + U U^T + diag(a) R diag(a),   a = sqrt(s * w).

``R`` has a unit diagonal, so ``Sigma_ii = d_i + (U U^T)_ii`` for every share:
the term moves no marginal variance, only how much of a column's own variance
co-moves with the other columns' as their histories did.

The network emits the term in the low-rank form every consumer of its
parameters already reads. With a factor ``Q`` of the correlation, ``R = Q
Q^T``, the scale matrix is ``diag(m + s * (1 - w)) + V V^T`` for the widened
factor ``V = [U, diag(a) Q]``, whose width is the head's rank plus the number
of columns of the request.
"""

from __future__ import annotations

import math
from typing import Dict, Final

import torch
import torch.nn.functional as F
from torch import Tensor

from jointfm_inference.interpreters.jointfm_1.correlation import gram_correlation
from jointfm_inference.interpreters.jointfm_1.input_scale import (
    history_scale_degeneracy,
)
from jointfm_inference.interpreters.jointfm_1.readouts import MAX_SOFTPLUS
from jointfm_inference.interpreters.jointfm_1.linalg import robust_cholesky

NO_HISTORY_CORRELATION: Final = "none"
"""``head_history_correlation`` of a head without the term."""

ROW_CHANGE_HISTORY_CORRELATION: Final = "row_changes"
"""``head_history_correlation`` of the term on the correlation of the history's row changes."""

HISTORY_CORRELATION_MODES: Final = (
    NO_HISTORY_CORRELATION,
    ROW_CHANGE_HISTORY_CORRELATION,
)

INITIAL_HISTORY_SHARE: Final = 0.05
"""Share every column and component has at a raw share of zero.

A share readout of zeros moves this share of each column's own variance onto
the history's correlation.
"""

INITIAL_SHARE_LOGIT: Final = math.log(
    INITIAL_HISTORY_SHARE / (1.0 - INITIAL_HISTORY_SHARE)
)
"""Offset added to a raw share before its sigmoid."""

MIN_HISTORY_ROWS: Final = 2
"""Fewest history rows that hold a row change."""

CORRELATION_JITTER: Final = torch.finfo(torch.float32).eps
"""Relative jitter the correlation's factorization starts and retries with.

One machine epsilon of float32, the type the correlation is factorized in: a
smaller increment rounds away on its unit diagonal and would leave a singular
correlation, as copied columns give, unchanged.
"""


def row_change_correlation(past: Tensor) -> Tensor:
    """Return the Pearson correlation of a history's row changes.

    A row change is the difference of two consecutive history rows. Its
    correlation across columns is that of the columns' innovations for a
    random walk and for a slowly reverting column, and it ignores a trend,
    which levels would read as a correlation of one. It does not depend on a
    column's units, so the history may be standardized or not, at any
    float32 magnitude: the Gram form of the centered changes
    (``gram_correlation`` of :mod:`jointfm_inference.interpreters.jointfm_1.correlation`) divides them
    by a power of two before its norm squares them.

    A column whose row changes define no scale, by the rule the input scale
    applies to levels (:func:`history_scale_degeneracy`), has no correlation
    with any column: its row and column are those of the identity. A history
    of two rows holds one change per column, so every column is such a column.

    Args:
        past: ``(B, T, D)`` history, ``T >= MIN_HISTORY_ROWS``; every cell
            counts.

    Returns:
        ``(B, D, D)`` float32 correlation with an exact unit diagonal,
        without gradient, computed outside autocast.

    Raises:
        ValueError: If ``past`` is not ``(B, T, D)`` or holds fewer than
            ``MIN_HISTORY_ROWS`` rows.
    """
    if past.ndim != 3:
        raise ValueError(f"past must have shape (B, T, D), got {tuple(past.shape)}")
    if int(past.shape[1]) < MIN_HISTORY_ROWS:
        raise ValueError(
            f"the history correlation term needs at least {MIN_HISTORY_ROWS} "
            f"history rows, got {int(past.shape[1])}"
        )
    with torch.no_grad(), torch.autocast(device_type=past.device.type, enabled=False):
        changes = past.to(dtype=torch.float32).diff(dim=1)
        degenerate, _spread, magnitude = history_scale_degeneracy(changes)
        centered = changes - changes.mean(dim=1, keepdim=True)
        return gram_correlation(centered, degenerate, magnitude)


def history_share(raw_share: Tensor) -> Tensor:
    """Return the history shares in ``(0, 1)`` of raw shares of any shape.

    ``w = sigmoid(raw + c)`` with ``c`` the logit of ``INITIAL_HISTORY_SHARE``,
    so a raw share of zero gives the initial share.
    """
    return torch.sigmoid(raw_share + INITIAL_SHARE_LOGIT)


def emit_history_lowrank_covariance(
    *,
    raw_diag: Tensor,
    factor: Tensor,
    raw_share: Tensor,
    correlation: Tensor,
    min_scale: float,
    dtype: torch.dtype,
) -> Dict[str, Tensor]:
    """Emit ``lowrank_diag`` and ``lowrank_U`` of a scale matrix with the history correlation term.

    ``lowrank_diag`` is ``m + s * (1 - w)`` and ``lowrank_U`` the widened
    factor ``[U, diag(a) Q]``, with ``s = softplus(raw_diag)`` capped at
    ``MAX_SOFTPLUS``, ``m = min_scale``, ``w`` the :func:`history_share` of
    ``raw_share``, ``a = sqrt(s * w)``, and ``Q`` the lower Cholesky factor of
    ``correlation``, computed in float32 outside autocast from a relative
    jitter of ``CORRELATION_JITTER``. Columns beyond the
    ``D_active`` the correlation covers get zero rows in the widened part, so
    they are uncorrelated with every column.

    Args:
        raw_diag: ``(B, H, K, D)`` raw diagonal readout at the column
            capacity ``D``.
        factor: ``(B, H, K, D, rank)`` covariance factor ``U``.
        raw_share: ``(B, H, K, D)`` raw history shares.
        correlation: ``(B, D_active, D_active)`` history correlation with a
            unit diagonal, ``D_active <= D``, shared by every horizon and
            component of a sample.
        min_scale: Additive floor ``m`` of the diagonal, in variance units.
        dtype: Dtype of the emitted parameters.

    Returns:
        ``lowrank_diag`` ``(B, H, K, D)`` and ``lowrank_U`` ``(B, H, K, D,
        rank + D_active)``.

    Raises:
        ValueError: on shapes that disagree.
    """
    if raw_share.shape != raw_diag.shape:
        raise ValueError(
            f"raw_share {tuple(raw_share.shape)} must match raw_diag "
            f"{tuple(raw_diag.shape)}"
        )
    if tuple(factor.shape[:-1]) != tuple(raw_diag.shape):
        raise ValueError(
            f"factor {tuple(factor.shape)} must be raw_diag's shape "
            f"{tuple(raw_diag.shape)} with a trailing rank axis"
        )
    batch_size, capacity = int(raw_diag.shape[0]), int(raw_diag.shape[-1])
    active_dim = int(correlation.shape[-1])
    if (
        correlation.ndim != 3
        or tuple(correlation.shape[:2]) != (batch_size, active_dim)
        or active_dim > capacity
    ):
        raise ValueError(
            f"correlation must have shape ({batch_size}, D_active, D_active) with "
            f"D_active <= {capacity}, got {tuple(correlation.shape)}"
        )
    with torch.autocast(device_type=raw_diag.device.type, enabled=False):
        own = torch.clamp(F.softplus(raw_diag.float()), max=MAX_SOFTPLUS)
        shifted = raw_share.float() + INITIAL_SHARE_LOGIT
        share = torch.sigmoid(shifted)
        # sqrt(s * w) as sqrt(s) * exp(log_sigmoid / 2), finite where w underflows.
        loading = own.sqrt() * torch.exp(0.5 * F.logsigmoid(shifted))
        correlation_factor = robust_cholesky(
            correlation.float(),
            initial_jitter=CORRELATION_JITTER,
            retry_start=CORRELATION_JITTER,
        )
        widened = loading[..., :active_dim, None] * correlation_factor[:, None, None]
        widened = F.pad(widened, (0, 0, 0, capacity - active_dim))
        lowrank_diag = min_scale + own * (1.0 - share)
        lowrank_U = torch.cat([factor.float(), widened], dim=-1)
    return {
        "lowrank_diag": lowrank_diag.to(dtype=dtype),
        "lowrank_U": lowrank_U.to(dtype=dtype),
    }


__all__ = [
    "CORRELATION_JITTER",
    "HISTORY_CORRELATION_MODES",
    "INITIAL_HISTORY_SHARE",
    "INITIAL_SHARE_LOGIT",
    "MIN_HISTORY_ROWS",
    "NO_HISTORY_CORRELATION",
    "ROW_CHANGE_HISTORY_CORRELATION",
    "emit_history_lowrank_covariance",
    "history_share",
    "row_change_correlation",
]
