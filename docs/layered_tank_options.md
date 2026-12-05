# Layered storage tank options

`LayeredTank` advances liquid and vapor cell masses and enthalpies, wall-node
temperatures, and a common vessel pressure. Its states and legacy fixed-step
entry point are available in v0.2.0. Select each extension independently at
construction or simulation time.

| Task | API | Inputs and behavior |
| --- | --- | --- |
| Dynamic inner wall | Existing `LayeredTankParameters` | Wall thermal capacity and wall-fluid transfer evolve with the tank. The existing scalar wall conductance remains available. |
| Temperature-dependent 316 wall conduction | `wall_vertical_316_thicknesses_m=(shell_m, head_m)` | Uses the horizontal vessel's shell and head geometry and the NIST 316 conductivity integral between adjacent wall bands. Use wall temperatures from 4 to 300 K. Leave the scalar wall conductance at zero when using this option. |
| Range-aware wall convection | `wall_heat_transfer_model="yang_west_2015_with_churchill_fallback"` | Uses Yang–West within its liquid and vapor Rayleigh ranges and Churchill–Chu for cells beyond those ranges. The strict Yang–West option is also available. |
| Interface sensitivity | `interface_heat_transfer_model="sakowski_2014_unscaled"` | Uses the published base correlation with a molecular-conduction floor. The full enclosure correction requires additional information. Use this option for sensitivity comparisons. |
| Spatial ambient heat paths | `BudgetedWallHeat(...)` as `wall_heat_callback` | Uses a user-supplied total UA, warm-side temperature, reference area fractions, and named path shares and node fractions. It redistributes the area-weighted heat budget as the cold-wall temperatures change. Set tank `ambient_UA_W_K=0` when the callback supplies the full ambient heat load. |
| Quasi-steady wall | `QuasiSteadyWallHeat(...)` as `fluid_heat_callback` | Uses prescribed node heat loads in W and adjacent conductances in W/K to solve an algebraic wall heat balance and return cell heat. Use isolated dynamic wall nodes and keep the separate wall heat callback unset for the same heat budget. The wall temperatures are available from `solve()`. |
| DPT-based initialization | `initialize_saturated_from_dpt(pressure_Pa, dpt_mmH2O, dpt_scale)` | Pass absolute pressure and a declared `DptEngineeringLevelScale`. The tank uses its own geometry to convert height to volume. The result requires both phases. The scale can be audited separately for clipping and instrument provenance. |

The geometry, insulation, support loads, valve commands, and sensor scaling
come from the caller. Valves and vents remain independent network components.
Use the tank's boundary callbacks to pass their resulting mass and enthalpy
flows into a standalone calculation.

## Conservative integration

```python
from lh2dt import LayeredIntegrationControl

steps = tank.simulate(
    initial,
    duration_s=3600.0,
    time_step_s=60.0,
    ambient_temperature_K=293.15,
    wall_heat_callback=wall_heat,
    integration_control=LayeredIntegrationControl(),
)
```

The control integrates cell total enthalpy and projects onto rigid volume while
preserving stored energy. It compares one RK4 step to two half steps on
pressure, mass, specific enthalpy and wall temperature. The finer state and
its boundary mass and energy are accepted once the normalized defect is at
most 1.0. Each accepted step exposes `integration_defect` and
`rejected_trials` alongside the conservation residuals.

The requested time step is an upper bound. The default minimum regular step
is the smaller of that bound and 0.05 s. An explicitly lower minimum can be
supplied when appropriate. Each trial may evaluate a callback at the same
time more than once. Callbacks should return deterministic values and have
no side effects. For a known schedule discontinuity, end a simulation segment
at the event and restart with the new boundary condition.

Pass `stop_at_liquid_cell_mass_kg` to return an accepted state when a liquid
cell reaches the specified positive threshold. The default time bracket is
0.25 s on the accepted trajectory. The caller handles remeshing or switches
to an independently selected single-phase model. Set `store_thermo=False`
if only states and diagnostics are needed. A separate
`conservative_cell_enthalpy=True` mode uses the conservative RK4 discretization
with the caller's step settings and without the step-doubling error control.

## Reproduce

```bash
python examples/run_layered_thermal_options.py
```

The example compares a legacy dynamic wall, an extended dynamic wall with
spatial heat paths, and a quasi-steady wall on a synthetic vessel. The
output includes absolute pressure, pressure rise, heat received, and
conservation residuals. A small conservation residual establishes numerical
closure. Assess pressure forecast accuracy with a separately documented test
window, boundary conditions and held-out observations.

[Model reference](model_reference.md) · [Interface reference](interface_reference.md) · [한국어](층별_저장탱크_선택_옵션.md)
