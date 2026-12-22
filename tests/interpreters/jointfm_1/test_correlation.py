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

"""Tests of the Gram form of a correlation."""

from __future__ import annotations

import pytest
import torch

from jointfm_inference.interpreters.jointfm_1.correlation import gram_correlation

ROWS, COLUMNS = 200, 4
# Per-column units at the ends of the float32 range, where a square of the
# series in its own units underflows or overflows, beside two ordinary ones.
UNITS = (4.2e-27, 1.0, 1e25, 3.0e-3)
# A size at which a general matrix product rounds some entry (i, j) apart
# from (j, i) on MKL's AVX2 kernel.
SYMMETRY_ROWS, SYMMETRY_COLUMNS = 2048, 128
# Compared through integer views, a signed zero counts.
_INTEGER_VIEW = {torch.float32: torch.int32, torch.float64: torch.int64}


def _series(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return ``(series, centered, magnitude)`` of one sample whose columns correlate."""
    generator = torch.Generator().manual_seed(0)
    shared = torch.randn(1, ROWS, 1, generator=generator, dtype=torch.float64)
    own = torch.randn(1, ROWS, COLUMNS, generator=generator, dtype=torch.float64)
    series = ((0.7 * shared + own) * torch.tensor(UNITS, dtype=torch.float64)).to(dtype)
    centered = series - series.mean(dim=1, keepdim=True)
    return series, centered, series.abs().amax(dim=1)


@pytest.mark.parametrize(
    ("dtype", "rtol"), [(torch.float32, 1e-5), (torch.float64, 1e-12)], ids=str
)
def test_the_gram_form_is_the_pearson_correlation_in_any_units(
    dtype: torch.dtype, rtol: float
) -> None:
    """For series centered over all rows the result is their Pearson correlation, whatever each column's units."""
    series, centered, magnitude = _series(dtype)
    degenerate = torch.zeros(1, COLUMNS, dtype=torch.bool)

    correlation = gram_correlation(centered, degenerate, magnitude)

    expected = torch.corrcoef((series[0].double() / torch.tensor(UNITS).double()).T)
    assert correlation.dtype == dtype
    assert float(expected[0, 1].abs()) > 0.2
    torch.testing.assert_close(
        correlation[0].double(), expected, rtol=rtol, atol=0.1 * rtol
    )
    assert torch.equal(
        torch.diagonal(correlation, dim1=-2, dim2=-1), torch.ones(1, COLUMNS).to(dtype)
    )


def test_a_degenerate_column_has_the_identitys_row_and_column() -> None:
    """A column marked as without a scale correlates with no column, non-finite entries included."""
    _series_, centered, magnitude = _series(torch.float32)
    centered[0, :, 1] = float("nan")
    magnitude[0, 1] = float("nan")
    centered[0, :, 3] = 0.0
    magnitude[0, 3] = 0.0
    degenerate = torch.tensor([[False, True, False, True]])

    correlation = gram_correlation(centered, degenerate, magnitude)

    assert bool(correlation.isfinite().all())
    for column in (1, 3):
        assert torch.equal(correlation[0, column], torch.eye(COLUMNS)[column])
        assert torch.equal(correlation[0, :, column], torch.eye(COLUMNS)[column])
    assert float(correlation[0, 0, 2].abs()) > 0.2


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
def test_the_correlation_is_exactly_symmetric_whatever_the_matrix_product_rounds(
    dtype: torch.dtype,
) -> None:
    """Entry ``(i, j)`` holds the bits of entry ``(j, i)``.

    A general matrix product need not sum ``<x_i, x_j>`` in the order it sums
    ``<x_j, x_i>``: MKL's AVX2 kernel rounds a pair of this size apart, which
    other kernels leave equal. A Cholesky factorization reads only the lower
    triangle, so a caller that reads the upper one would see another matrix
    than the factor states.
    """
    generator = torch.Generator().manual_seed(0)
    centered = torch.randn(
        2, SYMMETRY_ROWS, SYMMETRY_COLUMNS, generator=generator, dtype=dtype
    )
    centered -= centered.mean(dim=1, keepdim=True)
    degenerate = torch.zeros(2, SYMMETRY_COLUMNS, dtype=torch.bool)

    correlation = gram_correlation(centered, degenerate, centered.abs().amax(dim=1))

    assert torch.equal(
        correlation.view(_INTEGER_VIEW[dtype]),
        correlation.mT.view(_INTEGER_VIEW[dtype]),
    )
