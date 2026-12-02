"""Tests for DAB transistor loss calculations."""

from types import SimpleNamespace

import numpy as np
import pytest

from pcdt.topology.dab.dab_losses import transistor_turn_off_loss


@pytest.mark.parametrize(
    ("current", "expected_power"),
    [
        (1.5, 35.0),  # interpolated between the last two characterization points
        (4.0, 110.0),  # extrapolated using the final segment slope
    ],
)
def test_turn_off_loss_interpolates_and_extrapolates_energy(current: float, expected_power: float) -> None:
    """Check interpolation in range and linear extrapolation beyond the characterized range.

    :param current: Turn-off current used by the test in A
    :type current: float
    :param expected_power: Expected turn-off loss in W
    :type expected_power: float
    """
    transistor_dto = SimpleNamespace(
        name="test transistor",
        turn_off_fit_factors=None,
        turn_off_current_vec=np.array([0.0, 1.0, 2.0]),
        turn_off_energy_vec=np.array([0.0, 10.0, 25.0]),
        turn_off_voltage=100.0,
    )

    power = transistor_turn_off_loss(
        transistor_turn_off_current=current,
        transistor_dto=transistor_dto,
        v_dc=np.array(100.0),
        temperature=25.0,
        f_s=2.0,
        c_par=0.0,
    )

    assert power == pytest.approx(expected_power)
