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

"""Sample bounds as the contract states them.

A request may bound the draws it asks for. An interpreter redraws a draw that
falls outside a bound, up to :data:`DEFAULT_MAX_REDRAWS` rounds, and raises
:class:`UnmetSampleBoundError` when draws still miss, so the transport can
name the bound in its refusal.
"""

from __future__ import annotations

from typing import Final

import torch

SampleBound = float | int | torch.Tensor
"""A scalar bound for every column, or a tensor broadcast against the draws."""

DEFAULT_MAX_REDRAWS: Final = 100
"""Redraw rounds before draws that still miss a bound are refused."""


class UnmetSampleBoundError(RuntimeError):
    """Draws still fall outside a sample bound after every redraw.

    The distribution puts too little probability inside the bound for redraws
    to fill the requested draws, and drawing again does not change that, so
    the bound is what has to give. A caller that forwards the bound from a
    request reads which one from the attributes.

    Attributes:
        argument: ``"min_value"`` or ``"max_value"``, the argument the bound
            was passed as.
        column: The bound's column, an index on the last axis of the draws.
        bound: The bound's value in that column.
        failing: How many of the column's draws still miss the bound.
        total: How many draws the column has.
        redraws: The redraw rounds taken before giving up.
    """

    def __init__(
        self,
        message: str,
        *,
        argument: str,
        column: int,
        bound: float,
        failing: int,
        total: int,
        redraws: int,
    ) -> None:
        """Record the message and the bound the draws still miss."""
        super().__init__(message)
        self.argument = argument
        self.column = column
        self.bound = bound
        self.failing = failing
        self.total = total
        self.redraws = redraws


__all__ = ["DEFAULT_MAX_REDRAWS", "SampleBound", "UnmetSampleBoundError"]
