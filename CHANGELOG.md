# Changelog

## 0.2.1 — 2026-12-05

- Evaluate single-phase transport and heat capacity on the respective
  saturation branch for endpoint qualities within the existing tolerance.
  This supports CoolProp 8.1 without a dependency downgrade.
- Improve the radial-axial volume projection at machine-scale pressure
  differences while retaining the existing volume and energy tolerances.

## 0.2.0 — 2026-12-05

### Layered storage tank

- Added opt-in conservative layer enthalpy integration, step-doubling error
  control, accepted-step mass and energy checks, and a low-liquid handoff.
- Added geometry-aware NIST 316 wall conduction, a range-aware Yang–West
  convection option, and an unscaled Sakowski interface sensitivity option.
- Added spatial wall heat-budget allocation and a quasi-steady wall callback.
- Added saturated two-phase initialization from a supplied DPT scale.
- Added an executable synthetic comparison and English and Korean guides.
  The existing fixed-step workflow and tank wall defaults are preserved.

### Changes carried forward from the development branch

- Added explicit CSV/historian observation loading with timestamp, unit,
  pressure-basis, quality-mask, quiet-window, initialization/blind-split, and
  fixed-parameter comparison contracts.
- Added private asset-parameter provenance auditing for JSON/YAML configuration
  files. Facility values remain outside the public package.
- Added deterministic adaptive time stepping for `HomogeneousTank`, including
  event-time alignment, EOS-failure retry, change-limit retry, and structured
  failure diagnostics.
- Added a GUI-neutral `NetworkDraft` JSON contract for icon, port, position, and
  link authoring.
- Extended CI to Python 3.13 and current Node.js action runtimes.
