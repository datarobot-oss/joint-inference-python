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

"""The correlation of centered series as a Gram matrix of unit vectors."""

from __future__ import annotations

import torch
from torch import Tensor

from jointfm_inference.interpreters.jointfm_1.power_of_two import power_of_two_unit


def gram_correlation(centered: Tensor, degenerate: Tensor, magnitude: Tensor) -> Tensor:
    """Return the correlation of each sample's centered series, in the Gram form.

    With ``x_i`` the centered series of column ``i``,

        R_ij = <x_i, x_j> / (|x_i| |x_j|),   R_ii = 1,

    the Gram matrix of the unit vectors ``x_i / |x_i|``, so ``R`` is positive
    semidefinite with a unit diagonal. For series centered over all their
    rows it is their Pearson correlation.

    ``R`` does not depend on a column's units, and the norm is taken so that
    this holds at every magnitude of the dtype: each series is divided by its
    column's unit, the largest power of two at or below ``magnitude``
    (:func:`jointfm_inference.interpreters.jointfm_1.power_of_two.power_of_two_unit`), before it is
    squared. A centered entry is at most twice the magnitude, so every
    divided entry lies inside ``(-4, 4)``, while a float32 square in the
    series' own units underflows below about 1e-19 and overflows above about
    1e19, which reads a norm of zero or infinity for a column that has a
    scale. Dividing by a power of two changes a float's exponent alone, so
    ``R`` keeps the bits of the norm in the series' own units wherever that
    norm neither underflows nor overflows.

    ``R`` is exactly symmetric: a general matrix product may round
    ``<x_i, x_j>`` and ``<x_j, x_i>`` apart (MKL's AVX2 kernel does), so the
    upper triangle mirrors the lower one, the triangle a Cholesky
    factorization reads, whose bits stay the product's.

    Args:
        centered: ``(B, T, D)`` series in float32 or float64, each column
            centered over the rows it counts and zero in every other row.
        degenerate: ``(B, D)`` bool, true for a column whose series defines
            no scale; its entries may be anything, non-finite included.
        magnitude: ``(B, D)`` largest absolute value of each column's series
            before centering, in ``centered``'s dtype.

    Returns:
        ``(B, D, D)`` exactly symmetric correlation in ``centered``'s dtype
        with an exact unit diagonal; a degenerate column has the identity's
        row and column. The caller disables autocast and gradient tracking.

    Raises:
        TypeError: If ``magnitude`` is neither float32 nor float64.
    """
    direction = centered / power_of_two_unit(magnitude).unsqueeze(1)
    norm = direction.norm(dim=1)
    direction.div_(torch.where(degenerate, torch.ones_like(norm), norm).unsqueeze(1))
    direction.masked_fill_(degenerate.unsqueeze(1), 0.0)
    lower = (direction.transpose(1, 2) @ direction).tril_(-1)
    correlation = lower + lower.mT
    correlation.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    return correlation


__all__ = ["gram_correlation"]
