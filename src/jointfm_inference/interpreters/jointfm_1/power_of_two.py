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

"""The power-of-two unit of a float magnitude."""

from __future__ import annotations

import torch
from torch import Tensor

_EXPONENT_FIELDS: dict[torch.dtype, tuple[torch.dtype, int]] = {
    torch.float32: (torch.int32, 0x7F800000),
    torch.float64: (torch.int64, 0x7FF0000000000000),
}
"""Per binary float dtype (IEEE 754), the integer dtype of its width and the mask of its exponent bits."""


def power_of_two_unit(magnitude: Tensor) -> Tensor:
    """Return the largest power of two at or below each magnitude.

    A normal binary float (IEEE 754) is ``mantissa * 2**exponent`` with the
    mantissa in ``[1, 2)``, stored as a sign bit, the exponent bits, and the
    mantissa bits. Clearing the sign and the mantissa leaves ``2**exponent``,
    the unit ``u`` with ``u <= magnitude < 2 * u``. Dividing by a power of
    two changes a value's exponent alone, so a column divided by its unit
    lies inside ``(-2, 2)`` and keeps every cell's mantissa: a quotient is
    exact unless it falls below the dtype's smallest normal value, which only
    a cell smaller than its column's magnitude by the dtype's whole normal
    range reaches. Dividing by the magnitude itself rounds every cell.

    Args:
        magnitude: Non-negative values of any shape, in float32 or float64.

    Returns:
        The units, shaped like ``magnitude``, in its dtype and on its device.
        A zero or subnormal magnitude reads the dtype's smallest normal
        value, so the unit is never zero; an infinite or NaN magnitude reads
        infinity, so a column divided by it holds a NaN wherever a cell is
        non-finite. The units are read from the bits and carry no gradient.

    Raises:
        TypeError: If ``magnitude`` is neither float32 nor float64.
    """
    if magnitude.dtype not in _EXPONENT_FIELDS:
        raise TypeError(
            "power_of_two_unit reads float32 or float64 magnitudes, "
            f"got {magnitude.dtype}"
        )
    integer_dtype, exponent_mask = _EXPONENT_FIELDS[magnitude.dtype]
    exponent_bits = magnitude.view(integer_dtype) & exponent_mask
    smallest_normal = torch.finfo(magnitude.dtype).tiny
    return exponent_bits.view(magnitude.dtype).clamp_min(smallest_normal)


__all__ = ["power_of_two_unit"]
