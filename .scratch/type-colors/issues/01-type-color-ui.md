# Type-color UI: per-type pickers and MCS background toggle

Status: ready-for-agent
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
