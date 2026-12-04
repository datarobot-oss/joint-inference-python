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

"""Conditioning requests and the read-outs that answer them.

The transport resolves a request's ``condition`` block to a
:class:`ConditionRequest` over column indices, and an interpreter whose result
supports conditioning answers it with a :class:`ConditionalReadOut`. How the
conditional is computed is the interpreter's own concern.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final, Protocol, runtime_checkable

from torch import Tensor

DEFAULT_INTERVAL_POINTS: Final = 8192
"""Quasi-random points per component behind a multi-column box probability.

The walk's error falls roughly as the reciprocal of this count, and its working
set is one emission position wide, so the default buys about three significant
digits on a deep-tail region at negligible cost.
"""


@dataclass(frozen=True)
class ConditionRequest:
    """One conditioning request, resolved to column indices.

    Columns are indices into the request's columns -- the leading positions of
    the head's emitted joint at one emission position -- whatever their
    canonical role, because the head emits a joint over all of them. Bounds
    may be infinite on one side; a column carries at most one condition of
    either kind.

    Attributes:
        horizon: Index of the emission position every condition refers to.
        equality_columns: Columns pinned to a value.
        equality_values: The pinned values, positionally aligned.
        interval_columns: Columns confined to a range.
        interval_lower: Lower bounds, ``-inf`` for an open side.
        interval_upper: Upper bounds, ``+inf`` for an open side.
    """

    horizon: int
    equality_columns: tuple[int, ...] = ()
    equality_values: tuple[float, ...] = ()
    interval_columns: tuple[int, ...] = ()
    interval_lower: tuple[float, ...] = ()
    interval_upper: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        """Reject a request that is malformed independently of any head."""
        if self.horizon < 0:
            raise ValueError(f"horizon must not be negative, got {self.horizon}")
        if len(self.equality_columns) != len(self.equality_values):
            raise ValueError(
                "equality_columns and equality_values must have the same length"
            )
        if (
            not len(self.interval_columns)
            == len(self.interval_lower)
            == len(self.interval_upper)
        ):
            raise ValueError(
                "interval_columns, interval_lower and interval_upper must have "
                "the same length"
            )
        if not self.equality_columns and not self.interval_columns:
            raise ValueError("a conditioning request must carry at least one condition")
        conditioned = self.equality_columns + self.interval_columns
        if len(set(conditioned)) != len(conditioned):
            raise ValueError("a column carries at most one condition")
        if any(column < 0 for column in conditioned):
            raise ValueError("condition columns must not be negative")
        for value in self.equality_values:
            if not float(value) == float(value) or abs(float(value)) == float("inf"):
                raise ValueError("an equality condition needs a finite value")
        for lower, upper in zip(self.interval_lower, self.interval_upper):
            if not lower < upper:
                raise ValueError(
                    f"an interval needs lower < upper, got [{lower}, {upper}]"
                )
            if abs(lower) == float("inf") and abs(upper) == float("inf"):
                raise ValueError("an interval open on both sides is not a condition")

    @property
    def conditioned_columns(self) -> tuple[int, ...]:
        """Every column this request conditions, in ascending order."""
        return tuple(sorted(self.equality_columns + self.interval_columns))

    def read_out_columns(self, column_count: int) -> tuple[int, ...]:
        """Columns of the position whose conditional distribution is described."""
        conditioned = set(self.conditioned_columns)
        return tuple(
            column for column in range(column_count) if column not in conditioned
        )


@runtime_checkable
class ConditionalReadOut(Protocol):
    """The conditional at one emission position, as the return modes see it.

    Operations return tensors over every column of the request's position in
    the result-shape contract of :mod:`jointfm_inference.interface.contract`,
    with a single emission position on the horizon axis. A conditioned column
    carries what the request said about it: its pinned value, or the drawn
    value an interval condition produced.

    ``equality_log_density`` is the joint density of every pinned value at once,
    and ``region_log_probability`` the probability of the whole interval box
    given the pins; either is ``None`` when the request has no condition of
    that kind. ``interval_effective_sample_size`` and ``interval_points``
    describe the interval estimate, and are ``None`` without interval
    conditions.
    """

    equality_log_density: Tensor | None
    region_log_probability: Tensor | None
    interval_effective_sample_size: Tensor | None
    interval_points: int | None

    @property
    def read_out_columns(self) -> tuple[int, ...]:
        """Columns whose conditional distribution this read-out describes."""
        ...

    @property
    def sample_count(self) -> int:
        """Draws behind every read-out of this conditional."""
        ...

    def mean(self) -> Tensor:
        """Return the ``(B, 1, D)`` conditional mean."""
        ...

    def samples(self) -> Tensor:
        """Return ``(B, S, 1, D)`` draws from the conditional."""
        ...

    def quantiles(self, q: Sequence[float]) -> Tensor:
        """Return ``(Q, B, 1, D)`` marginal quantiles of the conditional."""
        ...

    def log_prob(self, values: Tensor) -> Tensor:
        """Score full-width ``(B, 1, D)`` values under the conditional."""
        ...


__all__ = ["DEFAULT_INTERVAL_POINTS", "ConditionRequest", "ConditionalReadOut"]
