"""Spatial allocation of an independently specified tank heat budget."""

from __future__ import annotations

import math

import numpy as np

from .layered_tank import LayeredTank, LayeredThermoState
from .natural_convection import churchill_chu_vertical_plate


class BudgetedWallHeat:
    """Route an equivalent-UA boundary through named warm-to-cold paths.

    Local receiving temperatures determine the relative heat flow. A common
    normalization preserves the reference area-weighted input at that same
    wall state. The closure applies to cold storage below the warm boundary.
    """

    def __init__(
        self,
        total_UA_W_K: float,
        warm_temperature_K: float,
        reference_area_fractions: tuple[float, ...],
        paths: tuple[tuple[str, float, tuple[float, ...]], ...],
    ) -> None:
        if not math.isfinite(total_UA_W_K) or total_UA_W_K < 0.0:
            raise ValueError("heat budget UA must be finite and non-negative")
        if not math.isfinite(warm_temperature_K) or warm_temperature_K <= 0.0:
            raise ValueError("warm temperature must be finite and positive")
        if not paths or len({name for name, _, _ in paths}) != len(paths):
            raise ValueError("heat paths must have unique names")
        count = len(reference_area_fractions)
        if count == 0:
            raise ValueError("at least one receiving wall node is required")
        self.reference = self._fractions(reference_area_fractions, count)
        shares = self._fractions(tuple(share for _, share, _ in paths), len(paths))
        distribution = np.stack([self._fractions(row, count) for _, _, row in paths])
        self.coefficients = total_UA_W_K * shares[:, None] * distribution
        self.warm_temperature_K = warm_temperature_K
        self.total_UA_W_K = total_UA_W_K

    @staticmethod
    def _fractions(values: tuple[float, ...], count: int) -> np.ndarray:
        array = np.asarray(values, dtype=float)
        if (array.shape != (count,) or not np.all(np.isfinite(array)) or np.any(array < 0.0)
                or not math.isclose(float(array.sum()), 1.0, rel_tol=0.0, abs_tol=1e-12)):
            raise ValueError("heat fractions must match their domain and sum to one")
        return array

    def path_node_heat_W(self, wall_temperatures_K: tuple[float, ...]) -> np.ndarray:
        wall = np.asarray(wall_temperatures_K, dtype=float)
        if wall.shape != self.reference.shape or not np.all(np.isfinite(wall)) or np.any(wall <= 0.0):
            raise ValueError("wall temperatures must be finite, positive and match the wall nodes")
        difference = self.warm_temperature_K - wall
        if np.any(difference < 0.0):
            raise ValueError("heat allocation requires wall temperatures at or below the warm boundary")
        reference_heat = self.total_UA_W_K * float(self.reference @ difference)
        allocated = self.coefficients * difference
        if reference_heat == 0.0:
            return np.zeros_like(self.coefficients)
        path_heat = float(allocated.sum())
        if path_heat <= 0.0:
            raise ValueError("no allocated path can accept the reference heat budget")
        return allocated * (reference_heat / path_heat)

    def __call__(self, _time_s: float, thermo) -> tuple[float, ...]:
        return tuple(self.path_node_heat_W(thermo.wall_temperatures_K).sum(axis=0))



class QuasiSteadyWallHeat:
    """Balance a fixed wall heat budget without thermal storage in the wall.

    Use as a fluid-heat callback on a tank with its dynamic wall thermally
    isolated. The temperature difference is a Churchill--Chu linearization
    input. Wall-node temperatures returned by solve() are algebraic results.
    """

    def __init__(
        self,
        tank: LayeredTank,
        node_heat_W: tuple[float, ...],
        conductance_W_K: tuple[float, ...],
        *,
        reference_temperature_difference_K: float = 1.0,
    ) -> None:
        p = tank.parameters
        if (p.wall_heat_transfer_model != "constant" or p.wall_liquid_U_W_m2K
                or p.wall_vapor_U_W_m2K or p.ambient_UA_W_K
                or p.wall_axial_conductance_W_K or p.wall_vertical_316_thicknesses_m
                or p.vertical_wall_circulation_model != "off"):
            raise ValueError("quasi-steady wall heat requires isolated dynamic wall nodes")
        loads = np.asarray(node_heat_W, dtype=float)
        edges = np.asarray(conductance_W_K, dtype=float)
        if loads.shape != (p.wall_node_count,) or not np.isfinite(loads).all():
            raise ValueError("node_heat_W requires one finite heat input per wall node")
        if (edges.shape != (p.wall_node_count - 1,) or not np.isfinite(edges).all()
                or (edges < 0.0).any()):
            raise ValueError("conductance_W_K requires one nonnegative value per wall-node pair")
        if not math.isfinite(reference_temperature_difference_K) or reference_temperature_difference_K <= 0:
            raise ValueError("the reference temperature difference must be finite and positive")
        self.tank = tank
        self.reference_temperature_difference_K = reference_temperature_difference_K
        self._node_heat_W = loads.copy()
        self._wall_matrix = (
            np.diag(np.r_[0.0, edges] + np.r_[edges, 0.0])
            - np.diag(edges, 1) - np.diag(edges, -1)
        )

    def solve(
        self, thermo: LayeredThermoState
    ) -> tuple[tuple[float, ...], tuple[float, ...], tuple[float, ...]]:
        """Return liquid-cell watts, vapor-cell watts, and wall-node kelvins."""
        liquid_count = len(thermo.liquid)
        cells = (*thermo.liquid, *thermo.vapor)
        liquid_height = thermo.liquid_height_m
        vapor_height = self.tank.shape.diameter - liquid_height
        heights = (liquid_height,) * liquid_count + (vapor_height,) * len(thermo.vapor)
        props = self.tank.properties
        coefficients = [
            churchill_chu_vertical_plate(
                wall_minus_bulk_temperature_K=self.reference_temperature_difference_K,
                characteristic_height_m=height,
                exchange_area_m2=1.0,
                density_kg_m3=cell.density_kg_m3,
                viscosity_Pa_s=props.viscosity_Pa_s(cell),
                thermal_conductivity_W_mK=props.thermal_conductivity_W_mK(cell),
                isobaric_heat_capacity_J_kgK=props.isobaric_heat_capacity_J_kgK(cell),
                expansion_coefficient_1_K=props.isobaric_expansion_coefficient_1_K(cell),
                gravity_m_s2=self.tank.parameters.gravity_m_s2,
            ).heat_transfer_coefficient_W_m2K
            for cell, height in zip(cells, heights, strict=True)
        ]
        coupling = np.asarray(thermo.wall_overlap_areas_m2) * np.asarray(coefficients)[:, None]
        fluid = np.asarray([cell.temperature_K for cell in cells])
        relative_fluid = fluid - fluid[0]
        relative_wall = np.linalg.solve(
            self._wall_matrix + np.diag(coupling.sum(axis=0)),
            self._node_heat_W + relative_fluid @ coupling,
        )
        wall = relative_wall + fluid[0]
        if not np.isfinite(wall).all() or (wall <= 0.0).any():
            raise ValueError("quasi-steady wall balance requires positive absolute temperatures")
        heat = (coupling * (relative_wall - relative_fluid[:, None])).sum(axis=1)
        return tuple(map(float, heat[:liquid_count])), tuple(map(float, heat[liquid_count:])), tuple(map(float, wall))

    def __call__(
        self, _time_s: float, thermo: LayeredThermoState,
    ) -> tuple[tuple[float, ...], tuple[float, ...]]:
        liquid, vapor, _ = self.solve(thermo)
        return liquid, vapor
