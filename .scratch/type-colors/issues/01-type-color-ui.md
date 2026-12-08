# Type-color UI: per-type pickers and MCS background toggle

Status: resolved
Type: task

## Context

The core type-color API and persistence are implemented (see
`../spec.md`). The library exposes:

- `Project.get_org_type_color(type) -> "#rrggbb"`
- `Project.set_org_type_color(type, color) -> "#rrggbb"`
- `Project.reset_org_type_colors() -> dict[str, str]`
- `Project.show(..., mcs_background="type" | "grey")`

Claude must not touch `src/app/ui.py` in the core change; this ticket owns all
UI edits.

## Requirements

1. Add a marimo cell for editing type colors, **separate from the existing
   "Show Mesh" cell**.
   - List the types currently loaded:
     `sorted({source.org_name for source in project.sources.values()})`.
   - One color input per type, prefilled with
     `project.get_org_type_color(type)`.
   - Use `wigglystuff`'s colorpicker; it returns a hex code.
   - An **Apply** run button writes every input via
     `project.set_org_type_color`.
   - A **Reset** run button calls `project.reset_org_type_colors()` and
     repopulates the pickers with the returned values.
   - Do not write on every keystroke.
2. Add the MCS background toggle to the existing "Show Mesh" cell, next to the
   MCS controls.
   - Options: `"type"` (default) and `"grey"`.
   - Forward it to `project.show(mcs_background=...)`.
3. Keep the revision pinned in `src/app/layouts/ui.grid.json` consistent with
   the new cell layout.

## Acceptance

- A loaded project shows one picker per type, with the resolved colors.
- Editing a picker and pressing Apply persists to `org_type_colors.json` and
  the next render uses the new color.
- Reset restores deterministic defaults for loaded types.
- Toggling the MCS background changes unpatched surfaces between type colors
  and neutral grey without changing patch colors.

## Comments

Implemented in `src/app/ui.py`:

- Added `wigglystuff.ColorPicker` (wigglystuff 0.6.3, installed into `morph`)
  and wrapped it with `mo.ui.anywidget(...)`; the selected hex is read from
  `picker.value["color"]`.
- The type-color controls are three marimo cells rather than one: a button
  cell (`Apply` / `Reset` run buttons), a picker cell that rebuilds the
  per-type pickers, and an apply cell. Marimo does not allow reading a UI
  element's value in the cell that defines it, so `Apply` and `Reset` need to
  be defined before the cells that react to them. Reset runs
  `project.reset_org_type_colors()` before the pickers are rebuilt, so the
  following render shows the reset values. Apply writes every picker value via
  `project.set_org_type_color(...)`; nothing is written per keystroke.
- Added `mcs_background_ui` (`"type"` default, `"grey"` option) to the
  `show_mesh` cell and forwarded it as `mcs_background=` to `project.show(...)`.
- `src/app/layouts/ui.grid.json` gained three trailing `{"position": null}`
  entries for the three new cells (appended in the same order). No grid
  positions were hand-computed; marimo auto-manages them.
- Added a commented `# "wigglystuff",` entry to `[project] dependencies` in
  `pyproject.toml`, following the existing commented-dependency convention.

Checks: `python -m compileall src/app` passed; `marimo check src/app/ui.py`
reports only the two pre-existing empty-cell warnings; `marimo export html`
ran the app successfully; `pytest tests/test_type_colors.py` passed (8 tests).
