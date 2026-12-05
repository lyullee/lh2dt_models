from dataclasses import replace

import pytest

from lh2dt import (
    BudgetedWallHeat,
    DptEngineeringLevelScale,
    HorizontalVesselGeometry,
    LayeredIntegrationControl,
    LayeredTank,
    LayeredTankParameters,
    QuasiSteadyWallHeat,
)


def test_wall_heat_budget_preserves_total_with_localized_paths():
    tank = LayeredTank(HorizontalVesselGeometry(1.0, 2.0, 0.25), LayeredTankParameters(wall_node_count=2))
    budget = BudgetedWallHeat(
        1.0, 300.0, (0.5, 0.5),
        (("base", 0.5, (0.5, 0.5)), ("nozzle", 0.5, (0.0, 1.0))),
    )
    state = replace(tank.initialize_saturated(130_000.0, 0.5), wall_temperatures_K=(20.0, 40.0))
    path_heat = budget.path_node_heat_W(state.wall_temperatures_K)
    assert path_heat[1, 0] == 0
    assert path_heat[1, 1] > 0
    assert sum(budget(0.0, tank.thermo(state))) == pytest.approx(270.0)
    with pytest.raises(ValueError, match="below the warm boundary"):
        budget.path_node_heat_W((20.0, 310.0))


def test_quasi_steady_wall_supplies_heat_once_in_adaptive_simulation():
    shape = HorizontalVesselGeometry(1.0, 2.0, 0.25)
    parameters = LayeredTankParameters(liquid_cell_count=1, vapor_cell_count=1, wall_node_count=3)
    tank = LayeredTank(shape, parameters)
    initial = tank.initialize_saturated(150_000.0, 0.5)
    callback = QuasiSteadyWallHeat(tank, (1.0, 4.0, 2.0), (1.0, 2.0))
    liquid, vapor, wall = callback.solve(tank.thermo(initial))
    assert sum(liquid + vapor) == pytest.approx(7.0, abs=1e-9)
    assert all(temperature > 0 for temperature in wall)
    results = tank.simulate(
        initial, 60.0, 10.0, 293.15,
        fluid_heat_callback=callback, integration_control=LayeredIntegrationControl(),
    )
    assert results[-1].cumulative_boundary_energy_J == pytest.approx(420.0)
    assert results[-1].state.wall_temperatures_K == initial.wall_temperatures_K
    assert abs(results[-1].total_energy_residual_J) < 1e-4
    active = LayeredTank(shape, replace(parameters, ambient_UA_W_K=0.05))
    with pytest.raises(ValueError, match="isolated dynamic wall"):
        QuasiSteadyWallHeat(active, (1.0, 4.0, 2.0), (1.0, 2.0))


def test_dpt_initialization_respects_nonlinear_horizontal_geometry():
    shape = HorizontalVesselGeometry(1.0, 2.0, 0.25)
    tank = LayeredTank(shape, LayeredTankParameters())
    scale = DptEngineeringLevelScale(0.0, 100.0, 0.0, 1.0, 70.0)
    initial = tank.initialize_saturated_from_dpt(150_000.0, 20.0, scale, 22.0)
    assert tank.thermo(initial).liquid_height_m == pytest.approx(0.2)
    assert initial.wall_temperatures_K == (22.0,) * tank.parameters.wall_node_count
    with pytest.raises(ValueError, match="both liquid and vapor"):
        tank.initialize_saturated_from_dpt(150_000.0, 0.0, scale)
