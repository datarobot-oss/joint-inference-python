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

"""The history correlation term of the Student-t head: its correlation, its emitted pair, and the network that serves it."""

from dataclasses import asdict

import pytest
import torch

from jointfm_inference.interpreters.jointfm_1.conditioning import (
    MixtureCovariance,
    condition_student_t_mixture,
)
from jointfm_inference.interpreters.jointfm_1.config import JointFMConfig
from jointfm_inference.interpreters.jointfm_1.head import StudentTHead
from jointfm_inference.interpreters.jointfm_1.history_correlation import (
    INITIAL_HISTORY_SHARE,
    emit_history_lowrank_covariance,
    history_share,
    row_change_correlation,
)
from jointfm_inference.interpreters.jointfm_1.input_scale import (
    history_scale_degeneracy,
)
from jointfm_inference.interpreters.jointfm_1.loader import load_model_from_checkpoint
from jointfm_inference.interpreters.jointfm_1.model import JointFM
from jointfm_inference.interpreters.jointfm_1.readouts import HistoryShareReadout
from jointfm_inference.interpreters.jointfm_1.sign_symmetry import symmetric_mixture
from jointfm_inference.interpreters.jointfm_1.linalg import cholesky_from_lowrank

from tests.support.models import checkpoint_mapping, tiny_config, tiny_model

B, H, K, D_ACTIVE, D_CAP, RANK = 2, 3, 2, 3, 4, 2
MIN_SCALE = 1e-4
PERMUTATION = torch.tensor([2, 0, 1])
TERM_CONFIG = tiny_config(head_history_correlation="row_changes")


def _walks(rho: float, *, rows: int = 4000, seed: int = 0) -> torch.Tensor:
    """Return a ``(1, rows, 2)`` pair of random walks whose steps correlate at ``rho``."""
    generator = torch.Generator().manual_seed(seed)
    shared = torch.randn(rows, 1, generator=generator)
    own = torch.randn(rows, 2, generator=generator)
    steps = rho**0.5 * shared + (1.0 - rho) ** 0.5 * own
    return steps.cumsum(dim=0).unsqueeze(0)


def _history(seed: int = 2, rows: int = 16) -> torch.Tensor:
    """Return ``(B, rows, D_ACTIVE)`` random walks whose first two columns co-move."""
    generator = torch.Generator().manual_seed(seed)
    steps = torch.randn(B, rows, D_ACTIVE, generator=generator)
    steps[..., 1] = 0.9 * steps[..., 0] + 0.1 * steps[..., 1]
    return steps.cumsum(dim=1)


def _term_model(seed: int = 0) -> JointFM:
    """Return a tiny network with the term and a share readout away from zero."""
    model = tiny_model(TERM_CONFIG, seed=seed)
    assert model.head.column_history is not None
    with torch.no_grad():
        model.head.column_history.output.weight.normal_(std=0.5)
    return model


def _scale_matrix(params: dict[str, torch.Tensor]) -> torch.Tensor:
    """Return ``diag(d) + U U^T`` of an emitted low-rank pair."""
    factor = params["lowrank_U"].double()
    return torch.diag_embed(params["lowrank_diag"].double()) + factor @ factor.mT


def test_row_change_correlation_reads_the_step_correlation_whatever_the_units() -> None:
    """The correlation is that of the steps, unchanged by a column's units or a trend."""
    past = _walks(0.5)
    correlation = row_change_correlation(past)
    assert correlation.dtype == torch.float32
    assert correlation.shape == (1, 2, 2)
    torch.testing.assert_close(
        torch.diagonal(correlation, dim1=-2, dim2=-1), torch.ones(1, 2)
    )
    assert float(correlation[0, 0, 1]) == pytest.approx(0.5, abs=0.04)

    trend = torch.linspace(0.0, 500.0, past.shape[1]).view(1, -1, 1)
    rescaled = past * torch.tensor([3.0, -0.01]) + trend
    moved = row_change_correlation(rescaled)
    assert float(moved[0, 0, 1]) == pytest.approx(
        -float(correlation[0, 0, 1]), abs=1e-3
    )


@pytest.mark.parametrize("unit", [4.2e-27, 1e25], ids=["underflow", "overflow"])
def test_row_change_correlation_holds_at_the_ends_of_the_float32_range(
    unit: float,
) -> None:
    """A column in units near 4e-27 or 1e25 correlates as it does in units near one.

    In the changes' own units the squares under the norm underflow float32
    below about 1e-19 and overflow above about 1e19: the norm reads zero,
    which leaves the column's row ``NaN``, or infinity, which leaves it the
    identity's.
    """
    past = _walks(0.92, rows=200).double()
    reference = row_change_correlation(past.float())
    assert float(reference[0, 0, 1]) == pytest.approx(0.92, abs=0.03)
    rescaled = past * torch.tensor([unit, 1.0], dtype=torch.float64)

    correlation = row_change_correlation(rescaled.float())

    assert float(correlation[0, 0, 1]) == pytest.approx(
        float(reference[0, 0, 1]), rel=1e-5
    )
    torch.testing.assert_close(correlation, reference, rtol=1e-5, atol=1e-6)


def _correlation_in_the_changes_own_units(past: torch.Tensor) -> torch.Tensor:
    """Return the correlation with the norm taken over the centered changes as they stand.

    Its upper triangle mirrors the lower one, as the correlation's does, because
    a matrix product may round ``(i, j)`` apart from ``(j, i)``.
    """
    changes = past.diff(dim=1)
    degenerate, _spread, _magnitude = history_scale_degeneracy(changes)
    centered = changes - changes.mean(dim=1, keepdim=True)
    norm = centered.norm(dim=1)
    direction = centered / torch.where(
        degenerate, torch.ones_like(norm), norm
    ).unsqueeze(1)
    direction = torch.where(
        degenerate.unsqueeze(1), torch.zeros_like(direction), direction
    )
    lower = (direction.transpose(1, 2) @ direction).tril(-1)
    correlation = lower + lower.mT
    correlation.diagonal(dim1=-2, dim2=-1).fill_(1.0)
    return correlation


def test_ordinary_histories_keep_the_bits_of_the_norm_in_the_changes_own_units() -> (
    None
):
    """Dividing the centered changes by a power of two before their norm rounds nothing.

    The comparison runs through integer views, on the CPU, on 64 histories
    whose columns' units run from 1e-12 to 1e12, where the squares of the
    changes in their own units neither underflow nor overflow, so a served
    request in such units is answered bit for bit as before.
    """
    histories, rows, columns = 64, 25, 6
    generator = torch.Generator().manual_seed(9)
    exponents = 24.0 * torch.rand(histories, 1, columns, generator=generator) - 12.0
    steps = torch.randn(histories, rows, columns, generator=generator)
    steps[..., 1] += 0.8 * steps[..., 0]
    past = (10.0 ** exponents.double() * (3.0 + steps.cumsum(dim=1))).float()
    # A column without a scale.
    past[0, :, 2] = 3.0

    correlation = row_change_correlation(past)

    expected = _correlation_in_the_changes_own_units(past)
    assert bool(correlation.isfinite().all())
    assert float(correlation[:, 0, 1].abs().min()) > 0.1
    assert torch.equal(correlation.view(torch.int32), expected.view(torch.int32))
    assert torch.equal(correlation[0, 2], torch.eye(columns)[2])


def test_row_change_correlation_is_the_same_under_reduced_precision() -> None:
    """Autocast does not round the history before its correlation is read."""
    past = _walks(0.3, rows=200)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        reduced = row_change_correlation(past)
    torch.testing.assert_close(
        reduced, row_change_correlation(past), rtol=0.0, atol=0.0
    )


def test_a_column_without_step_spread_is_uncorrelated_with_every_column() -> None:
    """A constant or exactly linear column gets the identity's row; a copy gets one."""
    walks = _walks(0.6, rows=300)[0]
    line = torch.arange(300, dtype=torch.float32).unsqueeze(-1) * 0.25
    past = torch.cat([walks, line, torch.ones(300, 1), walks[:, :1]], dim=-1).unsqueeze(
        0
    )
    correlation = row_change_correlation(past)[0]
    for flat in (2, 3):
        expected = torch.zeros(5)
        expected[flat] = 1.0
        torch.testing.assert_close(correlation[flat], expected)
        torch.testing.assert_close(correlation[:, flat], expected)
    assert float(correlation[0, 4]) == pytest.approx(1.0, abs=1e-5)
    assert torch.isfinite(correlation).all()


def test_a_history_of_two_rows_gives_the_identity() -> None:
    """One change per column has no spread, so no pair is correlated."""
    correlation = row_change_correlation(torch.randn(3, 2, 4))
    torch.testing.assert_close(correlation, torch.eye(4).expand(3, 4, 4))


def test_row_change_correlation_refuses_a_history_without_a_change() -> None:
    with pytest.raises(ValueError, match="at least 2 history rows"):
        row_change_correlation(torch.randn(1, 1, 3))
    with pytest.raises(ValueError, match=r"\(B, T, D\)"):
        row_change_correlation(torch.randn(4, 3))


def test_the_share_readout_starts_at_zero_and_follows_the_columns() -> None:
    readout = HistoryShareReadout(hidden=6, n_components=K)
    features = torch.randn(B, H, D_ACTIVE, 6)
    raw = readout(features, D_CAP)
    assert raw.shape == (B, H, K, D_CAP)
    assert float(raw.abs().max()) == 0.0
    assert float(history_share(raw).max()) == pytest.approx(INITIAL_HISTORY_SHARE)
    with torch.no_grad():
        readout.output.weight.normal_()
    raw = readout(features, D_CAP)
    permuted = readout(features[:, :, PERMUTATION], D_CAP)
    torch.testing.assert_close(
        permuted[..., :D_ACTIVE], raw[..., :D_ACTIVE][..., PERMUTATION]
    )
    assert float(raw[..., D_ACTIVE:].abs().max()) == 0.0
    with pytest.raises(ValueError, match="features must have shape"):
        readout(features[..., :5], D_CAP)
    with pytest.raises(ValueError, match="must be positive"):
        HistoryShareReadout(hidden=0, n_components=K)


def _emitted(
    raw_share: torch.Tensor,
) -> tuple[dict[str, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return an emitted pair at capacity with its raw diagonal, factor, and correlation."""
    generator = torch.Generator().manual_seed(0)
    raw_diag = torch.randn(B, H, K, D_CAP, generator=generator)
    factor = 0.3 * torch.randn(B, H, K, D_CAP, RANK, generator=generator)
    factor[..., D_ACTIVE:, :] = 0.0
    correlation = row_change_correlation(_history(rows=60))
    params = emit_history_lowrank_covariance(
        raw_diag=raw_diag,
        factor=factor,
        raw_share=raw_share,
        correlation=correlation,
        min_scale=MIN_SCALE,
        dtype=torch.float32,
    )
    return params, raw_diag, factor, correlation


def test_the_emitted_pair_is_the_scale_matrix_with_the_term() -> None:
    """``diag(d) + V V^T`` of the widened pair equals the term's formula, on the active columns."""
    raw_share = torch.randn(B, H, K, D_CAP, generator=torch.Generator().manual_seed(5))
    params, raw_diag, factor, correlation = _emitted(raw_share)
    assert params["lowrank_U"].shape == (B, H, K, D_CAP, RANK + D_ACTIVE)

    own = torch.nn.functional.softplus(raw_diag).double()
    share = history_share(raw_share).double()
    loading = (own * share).sqrt()[..., :D_ACTIVE]
    expected = (
        torch.diag_embed((MIN_SCALE + own * (1.0 - share))[..., :D_ACTIVE])
        + (factor.double() @ factor.double().mT)[..., :D_ACTIVE, :D_ACTIVE]
        + loading.unsqueeze(-1)
        * correlation.double()[:, None, None]
        * loading.unsqueeze(-2)
    )
    sigma = _scale_matrix(params)
    torch.testing.assert_close(
        sigma[..., :D_ACTIVE, :D_ACTIVE], expected, rtol=1e-5, atol=1e-6
    )
    # Absent columns keep their own variance and correlate with no column.
    assert float(sigma[..., D_ACTIVE:, :D_ACTIVE].abs().max()) == 0.0


def test_the_term_moves_no_marginal_variance() -> None:
    """Every share leaves ``Sigma_ii = d_i + (U U^T)_ii``."""
    for raw in (-30.0, 0.0, 2.0, 30.0):
        params, raw_diag, factor, _ = _emitted(torch.full((B, H, K, D_CAP), raw))
        variance = (
            torch.nn.functional.softplus(raw_diag)
            + MIN_SCALE
            + factor.square().sum(dim=-1)
        )
        torch.testing.assert_close(
            torch.diagonal(_scale_matrix(params), dim1=-2, dim2=-1).float()[
                ..., :D_ACTIVE
            ],
            variance[..., :D_ACTIVE],
            rtol=1e-4,
            atol=1e-6,
        )


def test_copied_columns_keep_a_positive_definite_scale_matrix() -> None:
    """A singular correlation, from a copied column, still gives a pair that factorizes."""
    past = _walks(0.5, rows=80)[0]
    correlation = row_change_correlation(
        torch.cat([past, past[:, :1]], dim=-1).unsqueeze(0)
    )
    params = emit_history_lowrank_covariance(
        raw_diag=torch.zeros(1, 1, 1, 3),
        factor=torch.zeros(1, 1, 1, 3, 1),
        raw_share=torch.full((1, 1, 1, 3), 200.0),
        correlation=correlation,
        min_scale=MIN_SCALE,
        dtype=torch.float32,
    )
    chol = cholesky_from_lowrank(params["lowrank_diag"], params["lowrank_U"])
    assert torch.isfinite(chol).all()
    sigma = _scale_matrix(params)[0, 0, 0]
    assert float(sigma[0, 2] / sigma[0, 0]) == pytest.approx(1.0, abs=1e-3)


def test_the_emission_refuses_shapes_that_disagree() -> None:
    raw = torch.zeros(B, H, K, D_CAP)
    factor = torch.zeros(B, H, K, D_CAP, RANK)
    correlation = torch.eye(D_ACTIVE).expand(B, D_ACTIVE, D_ACTIVE)

    def emit(**overrides: torch.Tensor) -> None:
        """Emit with one argument replaced."""
        arguments = dict(
            raw_diag=raw, factor=factor, raw_share=raw, correlation=correlation
        )
        arguments.update(overrides)
        emit_history_lowrank_covariance(
            **arguments, min_scale=MIN_SCALE, dtype=torch.float32
        )

    with pytest.raises(ValueError, match="raw_share"):
        emit(raw_share=raw[..., :2])
    with pytest.raises(ValueError, match="factor"):
        emit(factor=factor[:, :, :, :2])
    with pytest.raises(ValueError, match="correlation must have shape"):
        emit(correlation=torch.eye(D_CAP + 1).expand(B, D_CAP + 1, D_CAP + 1))


def test_the_head_refuses_inputs_that_do_not_match_its_term() -> None:
    def head(history_correlation: str) -> StudentTHead:
        """Return a small head with or without the term."""
        return StudentTHead(
            d_model=8,
            D=D_CAP,
            K=K,
            trunk_layers=1,
            trunk_hidden=8,
            covariance_rank=RANK,
            min_df=3.0,
            min_scale=MIN_SCALE,
            history_correlation=history_correlation,
        )

    context = torch.randn(B, H, 8)
    tokens = torch.randn(B, H, D_ACTIVE, 8)
    correlation = torch.eye(D_ACTIVE).expand(B, D_ACTIVE, D_ACTIVE)
    with pytest.raises(ValueError, match="has history correlation term"):
        head("row_changes")(context, column_tokens=tokens)
    with pytest.raises(ValueError, match="has no history correlation term"):
        head("none")(context, column_tokens=tokens, history_correlation=correlation)
    with pytest.raises(ValueError, match="history_correlation must be one of"):
        head("levels")


def test_the_network_widens_the_factor_and_keeps_every_marginal_variance() -> None:
    """The term changes how columns co-move, not how much each one varies."""
    model = _term_model()
    plain = tiny_model(tiny_config())
    plain.load_state_dict(
        {
            name: value
            for name, value in model.state_dict().items()
            if "column_history" not in name
        }
    )
    past = _history()
    with torch.no_grad():
        out = model(past, torch.arange(H))
        base = plain(past, torch.arange(H))

    assert out["lowrank_U"].shape == (
        B,
        H,
        K,
        D_ACTIVE,
        TERM_CONFIG.covariance_rank + D_ACTIVE,
    )
    for key in ("logits", "means", "df"):
        assert torch.equal(out[key], base[key])
    with_term, without = _scale_matrix(out), _scale_matrix(base)
    torch.testing.assert_close(
        torch.diagonal(with_term, dim1=-2, dim2=-1),
        torch.diagonal(without, dim1=-2, dim2=-1),
        rtol=1e-5,
        atol=1e-9,
    )
    # The co-moving pair gains covariance; the term leaves it positive definite.
    assert (with_term[..., 0, 1] > without[..., 0, 1]).all()
    assert float(torch.linalg.eigvalsh(with_term).min()) > 0.0


def test_the_networks_forecast_follows_a_column_permutation() -> None:
    """Reordering the history's columns reorders the forecast's scale matrix."""
    model = _term_model()
    past = _history()
    with torch.no_grad():
        out = model(past, torch.arange(H))
        moved = model(past[:, :, PERMUTATION], torch.arange(H))
    torch.testing.assert_close(
        _scale_matrix(moved),
        _scale_matrix(out)[..., PERMUTATION, :][..., PERMUTATION],
        rtol=1e-3,
        atol=1e-5,
    )
    torch.testing.assert_close(
        moved["means"], out["means"][..., PERMUTATION], rtol=1e-3, atol=1e-4
    )


def test_the_networks_correlation_does_not_depend_on_a_columns_units() -> None:
    """A positive per-column change of units rescales the scale matrix and nothing else."""
    model = _term_model()
    past = _history()
    units = torch.tensor([3.0, 0.02, 40.0])
    with torch.no_grad():
        sigma = _scale_matrix(model(past, torch.arange(H)))
        rescaled = _scale_matrix(model(past * units, torch.arange(H)))
    scale = (units.unsqueeze(-1) * units.unsqueeze(-2)).double()
    torch.testing.assert_close(rescaled, sigma * scale, rtol=5e-3, atol=1e-9)


def test_conditioning_on_the_widened_pair_matches_the_dense_scale_matrix() -> None:
    """The low-rank conditional of the widened factor equals the dense one's."""
    model = _term_model()
    with torch.no_grad():
        out = model(_history(), torch.arange(H))
    values = torch.zeros(B, H, D_ACTIVE)
    values[..., 0] = out["means"][..., 0, 0] + 1.5
    mask = torch.zeros(B, H, D_ACTIVE, dtype=torch.bool)
    mask[..., 0] = True

    lowrank = condition_student_t_mixture(
        out["logits"],
        out["means"],
        MixtureCovariance(lowrank_diag=out["lowrank_diag"], lowrank_U=out["lowrank_U"]),
        out["df"],
        values,
        mask,
    )
    dense = condition_student_t_mixture(
        out["logits"],
        out["means"],
        MixtureCovariance(
            chol=cholesky_from_lowrank(out["lowrank_diag"], out["lowrank_U"])
        ),
        out["df"],
        values,
        mask,
    )
    for from_lowrank, from_dense in zip(lowrank, dense):
        torch.testing.assert_close(from_lowrank, from_dense, rtol=1e-3, atol=1e-4)


def test_every_read_out_serves_a_forecast_with_the_term() -> None:
    """Draws, densities, means, and quantiles read the widened pair unchanged."""
    model = _term_model()
    with torch.no_grad():
        out = model(_history(), torch.arange(H))
        draws = model.head.sample(
            out, num_samples=4000, rng=torch.Generator().manual_seed(1)
        ).reshape(B, 4000, H, D_ACTIVE)
        density = model.head.log_prob(out, out["means"][:, :, 0])
        quantiles = model.head.quantiles(out, [0.1, 0.5, 0.9])
    assert torch.isfinite(density).all() and torch.isfinite(quantiles).all()
    centered = draws[0, :, 0] - draws[0, :, 0].mean(dim=0)
    drawn = centered.T @ centered / (centered.shape[0] - 1)
    drawn_correlation = float(drawn[0, 1] / (drawn[0, 0] * drawn[1, 1]).sqrt())
    assert drawn_correlation > 0.0


def test_a_checkpoint_with_the_term_round_trips_through_the_strict_loader() -> None:
    """The share readout's weight loads strictly and reproduces the forward."""
    model = _term_model()
    past = _history()

    reloaded, cfg = load_model_from_checkpoint(checkpoint_mapping(model))

    assert cfg.has_history_correlation
    with torch.no_grad():
        expected = model(past, torch.arange(2))
        actual = reloaded(past, torch.arange(2))
    for key in ("means", "lowrank_diag", "lowrank_U"):
        assert torch.equal(actual[key], expected[key])


def test_a_cfg_from_before_the_term_builds_the_head_without_it() -> None:
    """A checkpoint ``cfg`` without the key is the head every earlier export holds."""
    raw = asdict(tiny_config())
    del raw["head_history_correlation"]
    cfg = JointFMConfig.from_mapping(raw)
    assert not cfg.has_history_correlation
    assert tiny_model(cfg).head.column_history is None
    with pytest.raises(RuntimeError, match="column_history"):
        load_model_from_checkpoint({**checkpoint_mapping(_term_model()), "cfg": raw})


def test_the_config_refuses_an_unknown_term() -> None:
    with pytest.raises(ValueError, match="head_history_correlation must be one of"):
        tiny_config(head_history_correlation="levels")


def test_the_sign_symmetric_mixture_carries_the_term() -> None:
    """Negating the history keeps its correlation, so both halves join into one mixture with the widened factor."""
    model = _term_model()
    past = _history()
    with torch.no_grad():
        direct = model(past, torch.arange(H))
        mirrored = model(-past, torch.arange(H))
    torch.testing.assert_close(
        row_change_correlation(past), row_change_correlation(-past)
    )

    mixture = symmetric_mixture(direct, mirrored)

    width = TERM_CONFIG.covariance_rank + D_ACTIVE
    assert mixture["lowrank_U"].shape == (B, H, 2 * K, D_ACTIVE, width)
    assert torch.isfinite(model.head.log_prob(mixture, mixture["means"][:, :, 0])).all()
