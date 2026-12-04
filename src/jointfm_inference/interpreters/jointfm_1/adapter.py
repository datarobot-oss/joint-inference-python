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

"""Predictor adapter over one Student-t mixture parameter mapping.

Provides exact means and quantiles, sampling with rejection bounds,
log-densities, and exact conditioning on known columns.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch

from jointfm_inference.interpreters.jointfm_1.head import StudentTHead
from jointfm_inference.interpreters.jointfm_1.tail_map import ColumnTailMap

from jointfm_inference.interface.bounds import DEFAULT_MAX_REDRAWS, SampleBound

from .bounds import (
    _bound_error_fragment,
    _normalize_sample_bound,
    _redraw_failure,
    _sample_constraint_violations,
)
from .conditioning import MixtureCovariance, condition_student_t_mixture

DEFAULT_SAMPLE_COUNT = 100


class PredictorAdapter:
    """A head and the batched parameters ``(B, H, ...)`` of one forward."""

    def __init__(self, head: StudentTHead, params: Dict[str, torch.Tensor]) -> None:
        """Bind the head and its parameters.

        Raises:
            ValueError: when ``logits`` is not ``(B, H, K)`` or a parameter is
                not finite.
        """
        if params["logits"].ndim != 3:
            raise ValueError(
                f"logits must have shape (B, H, K), got {tuple(params['logits'].shape)}"
            )
        for name, value in params.items():
            if not torch.all(torch.isfinite(value)):
                raise ValueError(f"Parameter '{name}' contains NaNs or Infs")
        self.head = head
        self.params = params

    def _draw(self, n_samples: int, rng: Optional[torch.Generator]) -> torch.Tensor:
        """Draw ``(B, n_samples, H, D)`` samples from the head."""
        samples = self.head.sample(self.params, num_samples=n_samples, rng=rng)
        batch_times_samples, horizon_count, dim = samples.shape
        return samples.view(
            batch_times_samples // n_samples, n_samples, horizon_count, dim
        )

    def mean(self) -> torch.Tensor:
        """Return the exact ``(B, H, D)`` mean, the same for every seed."""
        return self.head.mean(self.params)

    def log_prob(self, values: torch.Tensor) -> torch.Tensor:
        """Return the ``(B, H)`` log-density of one ``(B, H, D)`` continuation."""
        if not torch.is_floating_point(values):
            raise TypeError("values must use a floating-point dtype")
        if not torch.all(torch.isfinite(values)):
            raise ValueError("values contains NaNs or Infs")
        reference = self.params["logits"]
        if values.ndim != 3 or tuple(values.shape[:2]) != tuple(reference.shape[:2]):
            raise ValueError(
                "log_prob values must have shape (B, H, D) matching the parameters' "
                f"{tuple(reference.shape[:2])}, got {tuple(values.shape)}"
            )
        return self.head.log_prob(
            self.params, values.to(device=reference.device, dtype=reference.dtype)
        )

    def sample(
        self,
        n_samples: int = DEFAULT_SAMPLE_COUNT,
        rng: Optional[torch.Generator] = None,
        min_value: SampleBound | None = None,
        max_value: SampleBound | None = None,
        max_retries: int = DEFAULT_MAX_REDRAWS,
    ) -> torch.Tensor:
        """Draw ``(B, n_samples, H, D)`` samples, redrawing out-of-bound ones.

        Args:
            n_samples: Draws per batch item and horizon.
            rng: Optional generator making the draws reproducible.
            min_value: Lower rejection bound; scalars apply to every column,
                tensors broadcast per column.
            max_value: Upper rejection bound, likewise.
            max_retries: Redraw rounds before a draw outside the bounds raises.

        Raises:
            UnmetSampleBoundError: when some draw still falls outside a bound
                after ``max_retries`` redraws; it names the bound most draws
                miss.
            RuntimeError: when only NaN draws remain after the redraws.
        """
        samples = self._draw(n_samples, rng)
        lower = _normalize_sample_bound(min_value, samples=samples, field="min_value")
        upper = _normalize_sample_bound(max_value, samples=samples, field="max_value")
        if (
            lower is not None
            and upper is not None
            and bool((lower > upper).any().item())
        ):
            raise ValueError("min_value must not exceed max_value")

        is_bad = _sample_constraint_violations(
            samples, min_value=lower, max_value=upper
        )
        for _ in range(max_retries):
            if not is_bad.any():
                break
            replacements = self._draw(n_samples, rng)
            samples = torch.where(
                is_bad.unsqueeze(-1).expand_as(samples), replacements, samples
            )
            is_bad = _sample_constraint_violations(
                samples, min_value=lower, max_value=upper
            )
        if is_bad.any():
            error_msg = f"Failed to satisfy constraints after {max_retries} retries."
            if lower is not None and (samples < lower).any():
                error_msg += _bound_error_fragment("min_value", lower)
            if upper is not None and (samples > upper).any():
                error_msg += _bound_error_fragment("max_value", upper)
            if torch.isnan(samples).any():
                error_msg += " NaN violation."
            raise _redraw_failure(
                error_msg,
                samples,
                min_value=lower,
                max_value=upper,
                redraws=max_retries,
            )
        return samples

    def quantiles(self, q: Sequence[float]) -> torch.Tensor:
        """Return exact marginal quantiles ``(len(q), B, H, D)``, the same for every seed."""
        return self.head.quantiles(self.params, q)

    def condition(self, values: torch.Tensor, mask: torch.Tensor) -> "PredictorAdapter":
        """Return the exact conditional over the columns ``mask`` leaves unknown.

        ``values`` is ``(B, H, D)`` and ``mask`` a ``(D,)`` boolean mask of the
        known columns. The returned adapter carries the reduced-width
        conditional in the head's own parameter mapping (with a dense
        Cholesky factor), so its sampling and scoring apply unchanged.

        Under a per-column tail map the known values are conditioned on
        through their latent images, and the conditional keeps the map of the
        unknown columns, anchors included, beside the conditioned latent. The
        map's log-derivative at the known values is the same for every
        component, so it leaves the posterior weights unchanged and is taken
        off every unnormalized weight, which makes their normalizer the
        density of the known data values rather than of their latent images.

        Raises:
            ValueError: on a malformed ``values`` or a known value the
                parameters' dtype cannot condition on: one so far from the
                mixture that the known block's squared Mahalanobis distance
                is not finite. Under a tail map that distance is the latent
                image's, which lies further out than the value wherever the
                map thins a tail, by the power one over the tail parameter;
                a value outside the map's envelope, or whose image overflows
                the dtype, is refused the same way.
            TypeError: when ``mask`` is not boolean.
        """
        means = self.params["means"]
        full_dim = means.shape[-1]
        if values.ndim != 3 or values.shape[-1] != full_dim:
            raise ValueError("values must have shape (B, H, D) with the full width D")
        if mask.dtype is not torch.bool:
            raise TypeError("mask must be a bool tensor")
        if mask.shape != (full_dim,):
            raise ValueError(f"mask must have shape ({full_dim},)")
        known = mask.to(device=means.device, dtype=torch.bool)
        tail_map = ColumnTailMap.from_params(self.params)
        known_columns = torch.nonzero(known).squeeze(1)
        latent_values = values
        if tail_map is not None and known_columns.numel():
            known_values = values.index_select(-1, known_columns)
            known_map = tail_map.columns(known_columns)
            latent_values = values.index_copy(
                -1, known_columns, known_map.to_latent(known_values)
            )
        new_logits, new_means, new_chol, new_df = condition_student_t_mixture(
            self.params["logits"],
            means,
            MixtureCovariance.from_params(self.params),
            self.params["df"],
            latent_values,
            known,
        )
        conditioned = {
            "logits": new_logits,
            "means": new_means,
            "chol": new_chol,
            "df": new_df,
        }
        if tail_map is not None:
            if known_columns.numel():
                log_derivative = (
                    tail_map.columns(known_columns)
                    .log_derivative(values.index_select(-1, known_columns))
                    .sum(dim=-1)
                )
                conditioned["logits"] = new_logits - log_derivative.unsqueeze(-1).to(
                    dtype=new_logits.dtype
                )
            conditioned.update(
                tail_map.columns(torch.nonzero(~known).squeeze(1)).to_params()
            )
        return PredictorAdapter(self.head, conditioned)


__all__ = ["PredictorAdapter"]
