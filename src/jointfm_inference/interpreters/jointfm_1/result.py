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

"""The distribution result of one JointFM 1 forward."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from torch import Tensor

from jointfm_inference.interface.bounds import SampleBound
from jointfm_inference.interface.conditions import (
    DEFAULT_INTERVAL_POINTS,
    ConditionRequest,
)

from .adapter import PredictorAdapter
from .conditional_query import MixtureConditionalReadOut, condition_at_position


class JointFM1DistributionResult:
    """The distribution-result operations of a JointFM 1 forward.

    Wraps the :class:`PredictorAdapter` of one forward and the request's
    column count. Every operation answers over the request's columns, and
    ``condition`` narrows to them before any algebra, so a conditional's
    read-out set, its tensors, and the caller's bounds all have the request's
    width.
    """

    def __init__(
        self,
        adapter: PredictorAdapter,
        *,
        active_column_count: int,
    ) -> None:
        """Bind one predictor adapter and the request's column count."""
        if not isinstance(adapter, PredictorAdapter):
            raise TypeError(
                f"adapter must be a PredictorAdapter, got {type(adapter).__name__}"
            )
        if active_column_count <= 0:
            raise ValueError("active_column_count must be a positive int")
        self._adapter = adapter
        self._active_column_count = active_column_count

    def mean(
        self,
        *,
        n_samples: int | None = None,
        rng: torch.Generator | None = None,
    ) -> Tensor:
        """Return the exact ``(B, H, D)`` predictive mean.

        The mean draws nothing, so the sampling controls are inert.
        """
        del n_samples, rng
        return self._adapter.mean()

    def samples(
        self,
        *,
        n_samples: int,
        rng: torch.Generator | None = None,
        min_value: SampleBound | None = None,
        max_value: SampleBound | None = None,
    ) -> Tensor:
        """Draw ``(B, S, H, D)`` samples over the request's columns."""
        return self._adapter.sample(
            n_samples=n_samples,
            rng=rng,
            min_value=min_value,
            max_value=max_value,
        )

    def quantiles(
        self,
        q: Sequence[float],
        *,
        n_samples: int,
        rng: torch.Generator | None = None,
    ) -> Tensor:
        """Return exact ``(Q, B, H, D)`` marginal quantiles.

        The quantiles draw nothing, so the sampling controls are inert.
        """
        del n_samples, rng
        return self._adapter.quantiles(q)

    def log_prob(self, values: Tensor) -> Tensor:
        """Score ``(B, H, D)`` observed values, returning ``(B, H)``."""
        return self._adapter.log_prob(values)

    def condition(
        self,
        request: ConditionRequest,
        *,
        n_samples: int,
        interval_points: int = DEFAULT_INTERVAL_POINTS,
        rng: torch.Generator | None = None,
        min_value: SampleBound | None = None,
        max_value: SampleBound | None = None,
    ) -> MixtureConditionalReadOut:
        """Answer one conditioning request over the executed request's columns."""
        return condition_at_position(
            self._adapter,
            request,
            n_samples=n_samples,
            interval_points=interval_points,
            rng=rng,
            min_value=min_value,
            max_value=max_value,
            column_count=self._active_column_count,
        )


__all__ = ["JointFM1DistributionResult"]
