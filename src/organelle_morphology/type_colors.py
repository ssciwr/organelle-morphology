"""Persistent display colors keyed by organelle type."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import matplotlib as mpl

from organelle_morphology.util import to_rgba

logger = logging.getLogger(__name__)

#: Per-project color file, mapping organelle type names to ``#rrggbb`` strings.
TYPE_COLOR_FILE = "org_type_colors.json"

#: Minimum saturation for an entry of ``tab10`` to be used as a default.
MIN_DEFAULT_SATURATION = 0.35


def type_palette() -> list[str]:
    """Return the default palette as lowercase ``#rrggbb`` strings.

    ``tab10`` without its near-grey entry: a type that defaults to the same
    grey as the uncoloured/background mesh would be invisible in the views
    that still use that neutral color.
    """
    palette = []
    for rgba in mpl.colormaps["tab10"].colors:
        red, green, blue = rgba[:3]
        high, low = max(red, green, blue), min(red, green, blue)
        saturation = 0.0 if high <= 0.0 else (high - low) / high
        if saturation < MIN_DEFAULT_SATURATION:
            continue
        palette.append(mpl.colors.to_hex((red, green, blue)))
    return palette


def default_type_color(organelle_type: str) -> str:
    """Return the deterministic default color of an organelle type.

    The type name is hashed with SHA-256 — not Python's ``hash``, which is
    salted per process — and the first 8 bytes pick an entry of
    :func:`type_palette`. Different types may collide; collisions are
    acceptable because these are defaults and users can override them.
    """
    digest = hashlib.sha256(organelle_type.encode("utf-8")).digest()
    palette = type_palette()
    index = int.from_bytes(digest[:8], "big") % len(palette)
    return palette[index]


def normalize_type_color(color: Any) -> str:
    """Normalize a user color to lowercase ``#rrggbb``.

    Accepts hex strings and RGB/RGBA sequences in 0-255 or 0-1 values, as
    understood by :func:`organelle_morphology.util.to_rgba`. Alpha is
    discarded: type colors are opaque by contract, and view-level opacity
    owns transparency.
    """
    rgba = to_rgba(color)
    return mpl.colors.to_hex(rgba[:3] / 255.0)


def color_file_path(project_path: Path | str) -> Path:
    """Return the path of the type color file of a project."""
    return Path(project_path) / TYPE_COLOR_FILE


def load_type_colors(path: Path) -> dict[str, str]:
    """Load and validate a type color file.

    A missing file is an empty mapping. A malformed file is logged and also
    treated as empty; an individually invalid entry is dropped and falls back
    to its type's default. Colors are cosmetic, so neither case aborts the
    project.
    """
    if not path.exists():
        return {}
    try:
        raw = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as error:
        logger.warning("Could not read type colors from %s: %s", path, error)
        return {}
    if not isinstance(raw, dict):
        logger.warning("Type color file %s must contain a JSON object", path)
        return {}

    colors = {}
    for name, value in raw.items():
        try:
            colors[str(name)] = normalize_type_color(value)
        except (TypeError, ValueError) as error:
            logger.warning(
                "Ignoring invalid color %r for organelle type %r in %s: %s",
                value,
                name,
                path,
                error,
            )
    return colors


def save_type_colors(path: Path, colors: dict[str, str]) -> None:
    """Write type colors atomically, sorted for stable diffs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(dict(sorted(colors.items())), indent=2) + "\n")
    os.replace(temporary, path)
