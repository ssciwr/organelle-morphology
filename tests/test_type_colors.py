import json

from organelle_morphology.type_colors import (
    TYPE_COLOR_FILE,
    default_type_color,
    load_type_colors,
    normalize_type_color,
    type_palette,
)


def test_type_palette_drops_near_grey_entries():
    palette = type_palette()
    assert len(palette) == 9
    assert len(set(palette)) == len(palette)
    assert all(color.startswith("#") and len(color) == 7 for color in palette)


def test_default_type_color_is_deterministic_and_in_palette():
    assert default_type_color("mito") == default_type_color("mito")
    assert default_type_color("mito") in type_palette()
    assert default_type_color("er") in type_palette()


def test_normalize_type_color_accepts_hex_rgb_and_rgba():
    assert normalize_type_color("#FF0000") == "#ff0000"
    assert normalize_type_color("red") == "#ff0000"
    assert normalize_type_color((255, 0, 0)) == "#ff0000"
    assert normalize_type_color((1.0, 0.0, 0.0)) == "#ff0000"
    assert normalize_type_color((255, 0, 0, 7)) == "#ff0000"


def test_add_source_materialises_type_color(project_with_sources):
    path = project_with_sources.path / TYPE_COLOR_FILE
    stored = json.loads(path.read_text())
    assert stored["mito"] == default_type_color("mito")
    assert project_with_sources.get_org_type_color("mito") == stored["mito"]


def test_set_org_type_color_persists(project_with_sources):
    project = project_with_sources
    assert project.set_org_type_color("mito", "#123456") == "#123456"

    stored = json.loads((project.path / TYPE_COLOR_FILE).read_text())
    assert stored["mito"] == "#123456"
    assert project.get_org_type_color("mito") == "#123456"
    # Reload from disk, as a new session would.
    assert load_type_colors(project.path / TYPE_COLOR_FILE)["mito"] == "#123456"


def test_reset_org_type_colors_recreates_defaults_for_loaded_types(
    project_with_sources,
):
    project = project_with_sources
    project.set_org_type_color("golgi", "#123456")
    project.set_org_type_color("mito", "#abcdef")

    reset = project.reset_org_type_colors()

    assert reset == {"mito": default_type_color("mito")}
    stored = json.loads((project.path / TYPE_COLOR_FILE).read_text())
    assert stored == reset


def test_unknown_type_gets_default_without_touching_file(project_with_sources):
    project = project_with_sources
    before = (project.path / TYPE_COLOR_FILE).read_text()

    assert project.get_org_type_color("golgi") == default_type_color("golgi")
    assert (project.path / TYPE_COLOR_FILE).read_text() == before


def test_invalid_file_entries_fall_back_to_default(project_with_sources):
    project = project_with_sources
    path = project.path / TYPE_COLOR_FILE
    path.write_text(json.dumps({"mito": "not-a-color", "er": "#00ff00"}))

    loaded = load_type_colors(path)

    assert loaded == {"er": "#00ff00"}
    # The invalid entry is simply dropped; its type falls back to the default.
    assert "mito" not in loaded
