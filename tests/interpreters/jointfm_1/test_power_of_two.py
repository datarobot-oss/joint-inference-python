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

"""Tests of the power-of-two unit of a float magnitude."""

from __future__ import annotations

import math
import re

import pytest
import torch

from jointfm_inference.interpreters.jointfm_1.power_of_two import power_of_two_unit

FLOAT_DTYPES = [torch.float32, torch.float64]


def _normal_magnitudes(dtype: torch.dtype) -> torch.Tensor:
    """Return normal magnitudes of ``dtype``: its ends, the neighbors of powers of two, and a seeded sample."""
    finfo = torch.finfo(dtype)
    zero = torch.zeros((), dtype=dtype)
    infinity = torch.full((), torch.inf, dtype=dtype)
    edges = torch.tensor([finfo.tiny, 1.0, 2.0, finfo.max], dtype=dtype)
    generator = torch.Generator().manual_seed(0)
    # frexp reads the smallest normal value as 0.5 * 2**low and the largest as
    # just under 2**high, so mantissas in [1, 2] times these powers stay normal.
    low, high = math.frexp(finfo.tiny)[1], math.frexp(finfo.max)[1] - 1
    exponents = torch.randint(low, high, (4096,), generator=generator)
    mantissas = 1.0 + torch.rand(4096, generator=generator, dtype=dtype)
    return torch.cat(
        [
            edges,
            torch.nextafter(edges[:3], infinity),
            torch.nextafter(edges[1:], zero),
            mantissas * torch.pow(torch.full((), 2.0, dtype=dtype), exponents),
        ]
    )


@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=str)
def test_unit_is_the_largest_power_of_two_at_or_below_a_magnitude(
    dtype: torch.dtype,
) -> None:
    """Over the dtype's normal range the unit is a power of two with ``unit <= m < 2 * unit``."""
    magnitude = _normal_magnitudes(dtype)
    finfo = torch.finfo(dtype)
    assert bool(((magnitude >= finfo.tiny) & (magnitude <= finfo.max)).all())

    unit = power_of_two_unit(magnitude.requires_grad_())

    assert unit.dtype == dtype and unit.shape == magnitude.shape
    assert not unit.requires_grad
    # frexp writes a value as mantissa * 2**exponent with the mantissa in [0.5, 1).
    assert bool((torch.frexp(unit).mantissa == 0.5).all())
    assert bool((unit <= magnitude).all())
    assert bool((magnitude < 2 * unit).all())


@pytest.mark.parametrize("dtype", FLOAT_DTYPES, ids=str)
def test_unit_of_a_magnitude_without_a_normal_power_of_two(dtype: torch.dtype) -> None:
    """Zero and a subnormal read the smallest normal value; infinity and NaN read infinity."""
    tiny = torch.finfo(dtype).tiny
    zero = torch.zeros((), dtype=dtype)
    smallest_subnormal = torch.nextafter(zero, torch.ones((), dtype=dtype))
    largest_subnormal = torch.nextafter(torch.full((), tiny, dtype=dtype), zero)
    assert 0.0 < float(smallest_subnormal) < float(largest_subnormal) < tiny
    magnitude = torch.stack(
        [
            zero,
            smallest_subnormal,
            largest_subnormal,
            torch.full((), torch.inf, dtype=dtype),
            torch.full((), torch.nan, dtype=dtype),
        ]
    ).reshape(5, 1)

    unit = power_of_two_unit(magnitude)

    expected = torch.tensor([tiny, tiny, tiny, torch.inf, torch.inf], dtype=dtype)
    assert torch.equal(unit, expected.reshape(5, 1))
    # A counted non-finite cell divided by its column's unit stays NaN.
    assert bool((magnitude[3:] / unit[3:]).isnan().all())


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.int64], ids=str)
def test_unit_refuses_another_dtype_by_name(dtype: torch.dtype) -> None:
    """Only float32 and float64 have an exponent mask here, and the refusal names the dtype."""
    with pytest.raises(TypeError, match=re.escape(str(dtype))):
        power_of_two_unit(torch.ones(3, dtype=dtype))
