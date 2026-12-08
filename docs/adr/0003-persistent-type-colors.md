# Persistent per-type display colors

Display colors are configured per **organelle type** and persisted in
`org_type_colors.json` in the project directory, because the project is the
unit that owns sources and is shared between sessions. The first time a
project meets a type (`Project.add_source`), the type's default is
materialised from a SHA-256 hash of the type name indexing `tab10` without its
grey entry. Adding a source therefore writes the file; that side effect is
deliberate, so the file is the single editable source of truth rather than a
cache of defaults.

Defaults are chosen from a colormap rather than a hue wheel so they stay
visually consistent with the MCS patch palette. Hash collisions between types
are accepted: defaults are cosmetic and can be overridden.

## Considered Options

- **Class attributes on `Organelle` subclasses**: rejected — colors could only
  change by editing Python, and per-project choices would be impossible.
- **In-memory project mapping**: rejected — user choices would vanish between
  sessions, which was the original complaint about random per-instance colors.
- **Compute defaults lazily and never write them**: rejected — the file would
  not show which colors are in effect, making the persisted config hard to
  discover or edit.
- **Hue from hash**: rejected — hue-only defaults ignore the established
  palette and can collide with patch colors.

## Consequences

- Deleting a type's entry resets it to the deterministic default;
  `Project.reset_org_type_colors()` recreates the file for the currently
  loaded types and drops stale ones.
- Color is display state only: it never enters cache keys and never affects
  analysis records.
- The MCS view paints unpatched surface with the type color by default,
  because it is the organelle the patches belong to;
  `show(mcs_background="grey")` keeps the older all-grey background when
  patch shapes matter more.
- Changing the default palette or hash changes only types that have not been
  materialised yet.
