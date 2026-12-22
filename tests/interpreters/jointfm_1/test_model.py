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

"""End-to-end invariants of the JointFM 1 network and its configuration."""

from dataclasses import asdict

import pytest
import torch

from jointfm_inference.interpreters.jointfm_1.config import JointFMConfig
from jointfm_inference.interpreters.jointfm_1.head import (
    AUTO_STANDARDIZATION_CENTER_KEY,
    AUTO_STANDARDIZATION_SCALE_KEY,
)
from jointfm_inference.interpreters.jointfm_1.model import SinusoidalPosition
from tests.support.models import TINY_CONFIG, tiny_config, tiny_model

BATCH, STEPS, COLUMNS, HORIZONS = 2, 8, 3, 5
HEAD_KEYS = ("logits", "means", "df", "lowrank_diag", "lowrank_U")


def _past() -> torch.Tensor:
    return torch.randn(
        BATCH, STEPS, COLUMNS, generator=torch.Generator().manual_seed(4)
    )


def test_forward_emits_data_space_parameters_for_the_active_columns() -> None:
    model = tiny_model()
    with torch.no_grad():
        out = model(_past(), torch.arange(HORIZONS))

    K, rank = TINY_CONFIG.n_mixtures, TINY_CONFIG.covariance_rank
    assert out["logits"].shape == (BATCH, HORIZONS, K)
    assert out["df"].shape == (BATCH, HORIZONS, K)
    assert out["means"].shape == (BATCH, HORIZONS, K, COLUMNS)
    assert out["lowrank_diag"].shape == (BATCH, HORIZONS, K, COLUMNS)
    assert out["lowrank_U"].shape == (BATCH, HORIZONS, K, COLUMNS, rank)
    assert out[AUTO_STANDARDIZATION_CENTER_KEY].shape == (BATCH, 1, COLUMNS)
    assert out[AUTO_STANDARDIZATION_SCALE_KEY].shape == (BATCH, 1, COLUMNS)


def test_history_values_are_embedded_in_float32_under_reduced_precision() -> None:
    """A bf16 forward embeds each history value at full precision.

    bf16 keeps 8 significant bits, so 1.500 and 1.502 are one bf16 value; an
    embedding that ran under autocast gave both rows the same token and lost
    the row-to-row changes of every smooth column.
    """
    model = tiny_model()
    past = torch.tensor([[[1.500], [1.502], [1.504]]])
    time_indices = torch.arange(3)
    assert past.to(torch.bfloat16)[0, 0, 0] == past.to(torch.bfloat16)[0, 1, 0]

    with torch.no_grad():
        exact = model._history_tokens(past, time_indices)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            reduced = model._history_tokens(past, time_indices)

    assert reduced.dtype == torch.float32
    torch.testing.assert_close(reduced, exact, rtol=0.0, atol=0.0)
    time_step = model.time_embed(time_indices)
    assert not torch.equal(reduced[0, 0] - time_step[0], reduced[0, 1] - time_step[1])


def test_a_horizon_forecast_does_not_depend_on_the_other_queried_horizons() -> None:
    model = tiny_model()
    past = _past()
    with torch.no_grad():
        alone = model(past, torch.tensor([2]))
        together = model(past, torch.tensor([0, 2, 5]))

    for key in HEAD_KEYS:
        torch.testing.assert_close(alone[key][:, 0], together[key][:, 1])


def test_a_per_column_affine_change_of_units_moves_the_forecast_with_it() -> None:
    """Standardizing by the last value and the history spread makes units irrelevant."""
    model = tiny_model()
    past = _past()
    shift = torch.tensor([100.0, -3.0, 0.5])
    factor = torch.tensor([10.0, 0.1, 2.0])
    horizons = torch.arange(HORIZONS)
    with torch.no_grad():
        base = model(past, horizons)
        moved = model(shift + factor * past, horizons)

    torch.testing.assert_close(moved["logits"], base["logits"])
    torch.testing.assert_close(moved["df"], base["df"])
    torch.testing.assert_close(
        moved["means"], shift + factor * base["means"], rtol=1e-4, atol=1e-3
    )
    torch.testing.assert_close(
        moved["lowrank_diag"], factor**2 * base["lowrank_diag"], rtol=1e-4, atol=1e-6
    )
    torch.testing.assert_close(
        moved["lowrank_U"],
        factor.unsqueeze(-1) * base["lowrank_U"],
        rtol=1e-4,
        atol=1e-5,
    )


def test_permuting_the_columns_permutes_every_per_column_output() -> None:
    """No parameter depends on a column's position, so the network is column-equivariant.

    The location readout's output layer is redrawn at random so every column's
    mean and diagonal carry a column-specific term on top of the shared base.
    """
    model = tiny_model()
    output = model.head.column_location.readout.output.weight
    with torch.no_grad():
        output.copy_(
            torch.randn(output.shape, generator=torch.Generator().manual_seed(7))
        )
    past = _past()
    perm = torch.tensor([2, 0, 1])
    horizons = torch.arange(HORIZONS)
    with torch.no_grad():
        base = model(past, horizons)
        permuted = model(past[..., perm], horizons)

    assert not torch.allclose(base["means"][..., 0], base["means"][..., 1])
    torch.testing.assert_close(permuted["logits"], base["logits"])
    torch.testing.assert_close(permuted["df"], base["df"])
    torch.testing.assert_close(permuted["means"], base["means"][..., perm])
    torch.testing.assert_close(
        permuted["lowrank_diag"], base["lowrank_diag"][..., perm]
    )
    torch.testing.assert_close(permuted["lowrank_U"], base["lowrank_U"][..., perm, :])


def test_forward_refuses_more_columns_than_the_capacity_and_misshaped_time_indices() -> (
    None
):
    model = tiny_model()
    with pytest.raises(ValueError, match="the capacity is 4"):
        model(torch.randn(1, STEPS, TINY_CONFIG.column_capacity + 1), torch.arange(2))
    with pytest.raises(ValueError, match=r"past_time_indices must have shape \(T,\)"):
        model(_past(), torch.arange(2), past_time_indices=torch.arange(STEPS - 1))


def test_config_round_trips_through_its_checkpoint_mapping() -> None:
    assert JointFMConfig.from_mapping(asdict(TINY_CONFIG)) == TINY_CONFIG


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"d_model": 0}, "d_model must be positive"),
        ({"pooling_seeds": 0}, "pooling_seeds must be positive"),
        ({"attention_time_blocks": -1}, "must be >= 0"),
        ({"attention_time_blocks": 0, "attention_row_blocks": 0}, "at least one"),
        ({"nhead": 3}, "divisible by nhead"),
        ({"pooling_nhead": 3}, "divisible by pooling_nhead"),
        ({"covariance_rank": 5}, "covariance_rank must not exceed column_capacity"),
        ({"attention_cnn_first_layers": -1}, "attention_cnn_first_layers must be >= 0"),
        ({"d_model": 9, "nhead": 3, "pooling_nhead": 3}, "d_model must be even"),
        (
            {"attention_cnn_kernel_size": 2},
            "attention_cnn_kernel_size must be a positive odd",
        ),
    ],
)
def test_config_refuses_sizes_the_network_cannot_be_built_with(
    overrides: dict[str, int], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        tiny_config(**overrides)


def test_sinusoidal_position_requires_an_even_width() -> None:
    with pytest.raises(ValueError, match="even dim"):
        SinusoidalPosition(3, max_len=4, base_freq=100.0)
