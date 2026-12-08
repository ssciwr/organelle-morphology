# Persistent per-type display colors

## Goal

Every organelle of a given **organelle type** shares one display color. The
color is configured per type, persisted per project, and overrides the old
behavior of random colors per instance or `tab20` colors chosen by set
iteration order.

## Terms

- **Organelle type**: the shared kind (`mito`, `er`, …), the key colors are
  stored under.
- **Type color**: the display color shared by all instances of a type.
- **Organelle instance**: one individual organelle of a type.

See `GLOSSARY.md`.

## Behavior

- The project stores a flat JSON object in `org_type_colors.json` at the
  project root: `{"mito": "#1f77b4", ...}`. Values are lowercase `#rrggbb`.
- When a project first meets a type (`Project.add_source`), the type's default
  color is materialised into the file. Existing entries are never overwritten.
- Defaults are deterministic: SHA-256 of the type name selects an entry from
  `tab10` with its near-grey entry removed (9 choices). Collisions are
  acceptable.
- `Project.get_org_type_color(type)` resolves a type to its stored color or
  its default without writing.
- `Project.set_org_type_color(type, color)` accepts hex or RGB/RGBA (0-255 or
  0-1), discards alpha, normalizes to lowercase `#rrggbb`, and writes
  immediately.
- `Project.reset_org_type_colors()` recreates the file with defaults for all
  currently loaded types and drops entries for types no longer present.
- A malformed file is treated as empty; an invalid individual entry is dropped
  and falls back to its default. Colors are cosmetic, so neither aborts the
  project.
- Default and MCS views paint each organelle with its type color. The MCS view
  keeps per-patch colors on top; `show(mcs_background="grey")` restores the
  neutral background so only patches are colored. `mcs_background="type"` is
  the default.
- Curvature and volume-threshold views keep their data-driven colors.
  `ids_highlight` and `color_instances` keep overriding type colors.
- `merged_meshes()` is unchanged.

## Out of scope

UI controls (color pickers and the MCS background toggle) are tracked in
`issues/01-type-color-ui.md`.
