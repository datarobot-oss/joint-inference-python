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

"""The time-index contract a mounted model reads request times under."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Any, Final, Sequence

import torch

from jointfm_inference.interface.checkpoint import (
    CHECKPOINT_INFERENCE_METADATA_KEY,
    CHECKPOINT_TIME_INDEX_SUPPORT_KEY,
)

DISCRETE_GRID_TIME_INDEX_ENCODING: Final = "discrete_grid"
"""Encoding of models that read time as integer steps on a regular grid."""

RELATIVE_GRID_STEP_TOLERANCE: Final = 1e-9
"""Largest residual, as a fraction of one grid step, that still counts as on the grid."""


@dataclass(frozen=True)
class TimeIndexSupport:
    """Time-index encoding, accepted request modes, and grid capacities.

    ``max_time_ctx`` bounds the history length and ``max_time_fut`` the
    furthest forecast step, both in grid steps.
    """

    encoding: str
    supported_request_time_index_modes: tuple[str, ...]
    max_time_ctx: int
    max_time_fut: int


def time_index_support_from_checkpoint(
    checkpoint: Mapping[str, Any],
) -> TimeIndexSupport:
    """Read the ``inference_metadata.time_index_support`` block of a checkpoint.

    Raises:
        ValueError: when the block is missing, lacks a field, carries a key
            outside :class:`TimeIndexSupport`, or names another encoding.
        TypeError: when a field has the wrong type.
    """
    inference_metadata = checkpoint.get(CHECKPOINT_INFERENCE_METADATA_KEY)
    if not isinstance(inference_metadata, Mapping):
        raise ValueError(f"checkpoint missing '{CHECKPOINT_INFERENCE_METADATA_KEY}'")
    raw = inference_metadata.get(CHECKPOINT_TIME_INDEX_SUPPORT_KEY)
    if not isinstance(raw, Mapping):
        raise ValueError(
            f"checkpoint '{CHECKPOINT_INFERENCE_METADATA_KEY}' missing "
            f"'{CHECKPOINT_TIME_INDEX_SUPPORT_KEY}'"
        )
    names = {field.name for field in fields(TimeIndexSupport)}
    missing = sorted(names - set(raw))
    unknown = sorted(set(raw) - names)
    if missing or unknown:
        raise ValueError(
            f"checkpoint '{CHECKPOINT_TIME_INDEX_SUPPORT_KEY}' block must hold "
            f"exactly the time-index support: missing {missing}, unknown {unknown}"
        )
    encoding = raw["encoding"]
    if encoding != DISCRETE_GRID_TIME_INDEX_ENCODING:
        raise ValueError(
            f"unsupported time-index encoding: expected "
            f"{DISCRETE_GRID_TIME_INDEX_ENCODING!r}, got {encoding!r}"
        )
    modes = raw.get("supported_request_time_index_modes")
    if not isinstance(modes, Sequence) or isinstance(modes, (str, bytes)):
        raise TypeError(
            "'supported_request_time_index_modes' must be a list of strings"
        )
    capacities = {}
    for field in ("max_time_ctx", "max_time_fut"):
        value = raw.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise TypeError(f"'{field}' must be a positive int, got {value!r}")
        capacities[field] = value
    return TimeIndexSupport(
        encoding=DISCRETE_GRID_TIME_INDEX_ENCODING,
        supported_request_time_index_modes=tuple(str(mode) for mode in modes),
        max_time_ctx=capacities["max_time_ctx"],
        max_time_fut=capacities["max_time_fut"],
    )


def positions_within_relative_step_tolerance(
    actual_positions: torch.Tensor,
    expected_positions: torch.Tensor,
    *,
    step_scale: float,
    relative_tolerance: float = RELATIVE_GRID_STEP_TOLERANCE,
) -> bool:
    """Return whether every position residual stays within a relative grid step."""
    if actual_positions.shape != expected_positions.shape:
        raise ValueError("actual_positions and expected_positions must have one shape")
    if step_scale <= 0.0:
        raise ValueError("step_scale must be positive")
    residual = torch.abs(actual_positions - expected_positions)
    return bool(
        torch.all(residual <= float(step_scale) * float(relative_tolerance)).item()
    )


__all__ = [
    "DISCRETE_GRID_TIME_INDEX_ENCODING",
    "RELATIVE_GRID_STEP_TOLERANCE",
    "TimeIndexSupport",
    "positions_within_relative_step_tolerance",
    "time_index_support_from_checkpoint",
]
