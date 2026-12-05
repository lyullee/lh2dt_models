from dataclasses import replace
import math

import pytest

from lh2dt import HorizontalVesselGeometry, LayeredTank, LayeredTankParameters
from lh2dt.natural_convection import sakowski_2014_unscaled_interface_coefficient_W_m2K
from lh2dt.solid_materials import (
    horizontal_vessel_wall_vertical_shape_factors_m,
    nist_316_wall_conduction_integral_W_m,
)


def test_spherical_shell_conduction_matches_analytic_resistance():
    radius, thickness = 1.2, 0.012
    sphere = HorizontalVesselGeometry(2.0 * radius, 0.0, radius)
    factors = horizontal_vessel_wall_vertical_shape_factors_m(
        sphere, shell_thickness_m=thickness, head_thickness_m=thickness, wall_node_count=4,
    )
    centers = (-0.75, -0.25, 0.25, 0.75)
    expected = [
        2.0 * math.pi * thickness / (math.atanh(upper) - math.atanh(lower))
        for lower, upper in zip(centers[:-1], centers[1:])
    ]
    assert factors == pytest.approx(expected, rel=1e-12)


def test_fourier_flux_sign_and_wall_energy_conservation():
    shape = HorizontalVesselGeometry(2.0, 4.0, 0.5)
    parameters = LayeredTankParameters(
        liquid_cell_count=1, vapor_cell_count=1, wall_node_count=4,
        wall_heat_capacity_J_K=1e6, wall_vertical_316_thicknesses_m=(0.010, 0.009),
    )
    tank = LayeredTank(shape, parameters)
    initial = tank.initialize_saturated(101325.0, 0.5)
    initial_rates = tank.derivative(initial, ((),), ((),), 293.15)
    assert initial_rates.wall_temperature_rates_K_s == (0.0,) * 4
    warmed = replace(initial, wall_temperatures_K=(20.0, 20.0, 20.0, 30.0))
    rates = tank.derivative(warmed, ((),), ((),), 293.15)
    assert rates.wall_temperature_rates_K_s[:2] == (0.0, 0.0)
    assert rates.wall_temperature_rates_K_s[2] > 0.0
    assert rates.wall_temperature_rates_K_s[3] < 0.0
    heat_rate = parameters.wall_heat_capacity_J_K * sum(
        fraction * rate
        for fraction, rate in zip(tank.wall_area_fractions, rates.wall_temperature_rates_K_s)
    )
    assert heat_rate == pytest.approx(0.0, abs=1e-10)
    assert nist_316_wall_conduction_integral_W_m(20.0, 30.0) == (
        -nist_316_wall_conduction_integral_W_m(30.0, 20.0)
    )
    with pytest.raises(ValueError, match="exclusive"):
        replace(parameters, wall_axial_conductance_W_K=1.0)
    with pytest.raises(ValueError, match="4--300"):
        nist_316_wall_conduction_integral_W_m(3.0, 30.0)


def test_sakowski_published_unscaled_interface_coefficient():
    properties = dict(
        diameter_m=2.0, density_kg_m3=1.0, viscosity_Pa_s=1.0,
        thermal_conductivity_W_mK=1.0, isobaric_heat_capacity_J_kgK=1.0,
        expansion_coefficient_1_K=1.0, gravity_m_s2=1.0,
    )
    # For these values, Ra = |delta T| * D^3 = 64 when delta T = ±8.
    for difference in (-8.0, 8.0):
        value = sakowski_2014_unscaled_interface_coefficient_W_m2K(
            delta_temperature_K=difference, **properties,
        )
        assert value == pytest.approx(0.08)
    assert sakowski_2014_unscaled_interface_coefficient_W_m2K(
        delta_temperature_K=0.0, **properties,
    ) == 0.0
