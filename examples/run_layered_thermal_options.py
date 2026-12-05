"""Compare three wall models on the same synthetic horizontal vessel."""

from dataclasses import replace
import json

from lh2dt import (
    BudgetedWallHeat,
    HorizontalVesselGeometry,
    LayeredIntegrationControl,
    LayeredTank,
    LayeredTankParameters,
    QuasiSteadyWallHeat,
)


def main() -> None:
    shape = HorizontalVesselGeometry(1.0, 3.0, 0.25)
    parameters = LayeredTankParameters(
        liquid_cell_count=1,
        vapor_cell_count=1,
        wall_node_count=4,
        wall_heat_capacity_J_K=50_000.0,
        distributed_boiling_model="saturated_liquid_complementarity",
    )
    ambient_K = 293.15
    duration_s = 600.0
    initial_pressure_Pa = 160_000.0
    fill_fraction = 0.4

    base = LayeredTank(shape, replace(
        parameters,
        ambient_UA_W_K=0.05,
        wall_liquid_U_W_m2K=5.0,
        wall_vapor_U_W_m2K=1.0,
    ))
    fixed = base.simulate(
        base.initialize_saturated(initial_pressure_Pa, fill_fraction), duration_s, 10.0, ambient_K,
    )

    dynamic = LayeredTank(shape, replace(
        parameters,
        wall_vertical_316_thicknesses_m=(0.008, 0.007),
        wall_heat_transfer_model="yang_west_2015_with_churchill_fallback",
    ))
    budget = BudgetedWallHeat(
        total_UA_W_K=0.05,
        warm_temperature_K=ambient_K,
        reference_area_fractions=dynamic.wall_area_fractions,
        paths=(
            ("insulation", 0.8, dynamic.wall_area_fractions),
            ("bottom support", 0.1, (1.0, 0.0, 0.0, 0.0)),
            ("top nozzle", 0.1, (0.0, 0.0, 0.0, 1.0)),
        ),
    )
    dynamic_initial = dynamic.initialize_saturated(initial_pressure_Pa, fill_fraction)
    adaptive = dynamic.simulate(
        dynamic_initial, duration_s, 30.0, ambient_K,
        wall_heat_callback=budget, integration_control=LayeredIntegrationControl(),
    )

    steady = LayeredTank(shape, parameters)
    steady_initial = steady.initialize_saturated(initial_pressure_Pa, fill_fraction)
    wall_load = budget(0.0, dynamic.thermo(dynamic_initial))
    steady_heat = QuasiSteadyWallHeat(steady, wall_load, (0.05, 0.05, 0.05))
    quasi = steady.simulate(
        steady_initial, duration_s, 30.0, ambient_K,
        fluid_heat_callback=steady_heat, integration_control=LayeredIntegrationControl(),
    )
    for label, steps in (("fixed-step wall", fixed), ("dynamic wall", adaptive), ("quasi-steady wall", quasi)):
        last = steps[-1]
        print(json.dumps({
            "model": label,
            "final_pressure_Pa": last.state.pressure_Pa,
            "pressure_rise_Pa": last.state.pressure_Pa - initial_pressure_Pa,
            "accepted_steps": len(steps),
            "rejected_trials": sum(step.rejected_trials for step in steps),
            "boundary_heat_J": last.cumulative_boundary_energy_J,
            "mass_residual_kg": last.total_mass_residual_kg,
            "energy_residual_J": last.total_energy_residual_J,
        }))


if __name__ == "__main__":
    main()
