from trimesh import Trimesh
from trimesh.path import Path3D
from organelle_morphology.project import Project
from organelle_morphology.records import Record
from organelle_morphology.util import BACKGROUND_RGBA, to_rgba
from .synthetic_data_generator import generate_synthetic_dataset

import pytest
import pathlib
import numpy as np


def test_synthetic_data_generation(synthetic_data, tmp_path):
    """Check the synthetic data generation"""

    generate_synthetic_dataset()

    # test data from custom dir
    project_path_custom, original_meshes_custom = generate_synthetic_dataset(
        working_dir=tmp_path, n_objects=30, object_size=20, object_distance=100, seed=42
    )
    # test default data
    project_path, original_meshes = synthetic_data

    # assert custom meshes and original meshes are the same.
    # for this we will only compare the area of the meshes
    for mesh_custom, mesh_orig in zip(
        original_meshes_custom.values(), original_meshes.values()
    ):
        assert np.isclose(mesh_custom["area"], mesh_orig["area"])

    project_path = pathlib.Path(project_path)
    for p_path in [project_path, project_path_custom]:
        assert (p_path / "synth_data.n5").exists()
        assert (p_path / "synth_data.xml").exists()

        organell_path = p_path / "synth_data.n5"
        assert (organell_path / "setup0" / "timepoint0" / "s0").exists()
        assert (organell_path / "setup0" / "timepoint0" / "s3").exists()


def test_valid_project_init(synthetic_data, client):
    """Checks standard construction of the Project object"""
    cebra_project_path = synthetic_data[0]
    # With a pathlib.Path object
    project = Project(project_path=cebra_project_path, client=client)
    assert project.path.samefile(cebra_project_path)

    # With a string path
    project = Project(project_path=str(cebra_project_path), client=client)
    assert project.path.samefile(cebra_project_path)


def test_project_clipping(synthetic_data, client):
    """Checks that the clipping values are correctly validated"""
    cebra_project_path = synthetic_data[0]

    # A correct clipping
    clip = ((0.2, 0.2, 0.2), (0.8, 0.8, 0.8))
    project = Project(project_path=cebra_project_path, clipping=clip, client=client)
    assert np.all(project.clipping == clip)

    # Incorrect clippings throw

    with pytest.raises(ValueError):
        Project(
            project_path=cebra_project_path,
            clipping=((0.2, 0.2), (0.8, 0.8)),
            client=client,
        )

    with pytest.raises(ValueError):
        Project(
            project_path=cebra_project_path,
            clipping=((0.2, 0.6, 0.2), (0.8, 0.5, 0.8)),
            client=client,
        )
    with pytest.raises(ValueError):
        Project(
            project_path=cebra_project_path,
            clipping=((-0.2, 0.2, 0.2), (0.8, 0.5, 0.8)),
            client=client,
        )
    with pytest.raises(ValueError):
        Project(
            project_path=cebra_project_path,
            clipping=((0.2, 0.2, 0.2), (0.8, 1.5, 0.8)),
            client=client,
        )
    # add a source and check that the clipping is correctly propagated
    project.add_source(xml_path="synth_data", organelle="mito")
    assert list(project.sources.values())[0].data.shape == (141, 144, 198)


def test_add_source(synthetic_data, client):
    """Check adding source to a given project"""
    project = Project(synthetic_data[0], client=client)
    source_dict = {"mito": "synth_data", "unknown": "synth_data"}
    for oid, source in source_dict.items():
        if oid == "unknown":
            with pytest.raises(ValueError):
                project.add_source(xml_path=source, organelle=oid)
            continue
        else:
            project.add_source(xml_path=source, organelle=oid)
            # Check that we actually added organelles
            assert project.get_organelles(ids=f"{oid}_*")

            with pytest.raises(ValueError, match="Source already loaded!"):
                project.add_source(xml_path=source, organelle=oid)

    assert "synth_data" in project.sources
    s = project.sources["synth_data"]
    assert s.project == project


def test_add_source_wrong_source(synthetic_data, client):
    project = Project(synthetic_data[0], client=client)
    project._mcs_labels["0.0-0.1,-"] = {"organelles": set()}
    with pytest.raises(FileNotFoundError):
        project.add_source("wrong_source", "mito")
    # A source that fails to load must not invalidate existing MCS results.
    assert "0.0-0.1,-" in project._mcs_labels


def test_skeletonize_wavefront(mocker, project_with_sources):
    mock_gen_skel = mocker.patch.object(
        project_with_sources.sources["synth_data"], "generate_skeletons"
    )
    mock_gen_skel.return_value = [None]

    project_with_sources.skeletonize_wavefront()
    mock_gen_skel.assert_called_once()


def test_skeletonize_vertex_clusters(mocker, project_with_sources):
    mock_gen_skel = mocker.patch.object(
        project_with_sources.sources["synth_data"], "generate_skeletons"
    )
    mock_gen_skel.return_value = [None]

    project_with_sources.skeletonize_vertex_clusters()
    mock_gen_skel.assert_called_once()


def test_show_plain(project_with_sources, mocker):
    p: Project = project_with_sources

    mock_util_show = mocker.patch("organelle_morphology.project.show")

    p.show()
    mock_util_show.assert_called_once()
    to_show = mock_util_show.call_args[0][0]
    assert len(to_show) == 3
    assert isinstance(to_show[0], Trimesh)  # mesh
    assert isinstance(to_show[1], Path3D)  # box
    assert isinstance(to_show[2], Trimesh)  # axes
    # One organelle type: every instance shares its type color.
    colors = np.unique(to_show[0].visual.vertex_colors, axis=0)
    assert colors.shape == (1, 4)
    np.testing.assert_array_equal(colors[0], to_rgba(p.get_org_type_color("mito")))


def test_show_skeleton(project_with_sources, mocker):
    p: Project = project_with_sources

    mock_util_show = mocker.patch("organelle_morphology.project.show")

    p.show(skeleton=True)
    mock_util_show.assert_called_once()
    to_show = mock_util_show.call_args[0][0]
    assert len(to_show) == 3
    assert isinstance(to_show[0], Trimesh)
    assert isinstance(to_show[1], Path3D)
    assert isinstance(to_show[2], Trimesh)  # axes
    assert np.all(to_show[0].visual.vertex_colors[:, -1] == 100)


def test_show_curvature(project_with_sources, mocker):
    p: Project = project_with_sources
    s = project_with_sources.sources["synth_data"]

    mock_util_show = mocker.patch("organelle_morphology.project.show")
    mock_curvature = mocker.patch.object(s, "get_meshes_curvature_colored")
    mock_curvature.return_value = s.meshes

    p.show(curvature=True)
    mock_curvature.assert_called_once()
    mock_util_show.assert_called_once()
    to_show = mock_util_show.call_args[0][0]
    assert len(to_show) == 3
    assert isinstance(to_show[0], Trimesh)
    assert isinstance(to_show[1], Path3D)
    assert isinstance(to_show[2], Trimesh)


def test_show_highlight(project_with_sources, mocker):
    p: Project = project_with_sources

    mock_util_show = mocker.patch("organelle_morphology.project.show")
    p.show(ids_highlight="Nothing")

    to_show = mock_util_show.call_args[0][0]
    colors = np.unique(to_show[0].visual.vertex_colors, axis=0)
    assert len(colors) == 1

    p.show(ids_highlight="mito*")
    to_show = mock_util_show.call_args[0][0]
    colors2 = np.unique(to_show[0].visual.vertex_colors, axis=0)
    assert len(colors2) == 1
    assert np.any(colors[0] != colors2[0])


def test_show_mcs_shows_requested_label(project_with_sources, mocker):
    """Showing an MCS must not silently start another (all-to-all) search."""
    p: Project = project_with_sources
    mocker.patch("organelle_morphology.project.show")
    search = mocker.patch.object(p, "search_mcs")
    label = "0.0-0.05,mito-er"
    p._mcs_labels[label] = {
        "max_distance": 0.05,
        "min_distance": 0.0,
        "ids_filter_1": "mito*",
        "ids_filter_2": "er*",
        "subdivision_depth": 3,
        "organelles": {"mito_0015"},
    }

    p.show(mcs_label=label)

    search.assert_not_called()


def test_show_mcs_forwards_id_filters(project_with_sources, mocker):
    """A band-only MCS view passes the user's filters to the search."""
    p: Project = project_with_sources
    mocker.patch("organelle_morphology.project.show")
    search = mocker.patch.object(p, "search_mcs")
    label = "0.0-0.05,mito-er"
    p._mcs_labels[label] = {
        "max_distance": 0.05,
        "min_distance": 0.0,
        "organelles": set(),
    }
    search.return_value = label

    p.show(mcs_max=0.05, mcs_ids_filter_1="mito*", mcs_ids_filter_2="er*")

    search.assert_called_once_with(
        max_distance=0.05,
        min_distance=0.0,
        ids_filter_1="mito*",
        ids_filter_2="er*",
    )


def test_show_mcs_unknown_label_raises(project_with_sources, mocker):
    p: Project = project_with_sources
    mocker.patch("organelle_morphology.project.show")
    with pytest.raises(ValueError, match="Unknown MCS label"):
        p.show(mcs_label="does-not-exist")


def test_show_mcs_background_uses_type_color_by_default(project_with_sources, mocker):
    p: Project = project_with_sources
    mock_util_show = mocker.patch("organelle_morphology.project.show")
    label = "0.0-0.05,-"
    p._mcs_labels[label] = {
        "max_distance": 0.05,
        "min_distance": 0.0,
        "organelles": {"mito_0015"},
    }

    p.show(mcs_label=label)

    colors = np.unique(mock_util_show.call_args[0][0][0].visual.vertex_colors, axis=0)
    assert colors.shape == (1, 4)
    np.testing.assert_array_equal(colors[0], to_rgba(p.get_org_type_color("mito")))


def test_show_mcs_background_can_stay_grey(project_with_sources, mocker):
    p: Project = project_with_sources
    mock_util_show = mocker.patch("organelle_morphology.project.show")
    label = "0.0-0.05,-"
    p._mcs_labels[label] = {
        "max_distance": 0.05,
        "min_distance": 0.0,
        "organelles": {"mito_0015"},
    }

    p.show(mcs_label=label, mcs_background="grey")

    colors = np.unique(mock_util_show.call_args[0][0][0].visual.vertex_colors, axis=0)
    assert colors.shape == (1, 4)
    np.testing.assert_array_equal(colors[0], BACKGROUND_RGBA)


def test_show_rejects_unknown_mcs_background(project_with_sources, mocker):
    mocker.patch("organelle_morphology.project.show")
    with pytest.raises(ValueError, match="mcs_background"):
        project_with_sources.show(mcs_background="blue")


def test_show_opacity_keeps_face_color_model(project_with_sources, mocker):
    """Opacity must not convert face colors to averaged vertex colors."""
    p: Project = project_with_sources
    mock_util_show = mocker.patch("organelle_morphology.project.show")

    p.show(opacity=0.3)

    mesh = mock_util_show.call_args[0][0][0]
    assert mesh.visual.kind == "face"
    assert np.all(mesh.visual.face_colors[:, 3] == int(0.3 * 255))


def test_source_cache_clear_invalidates_mcs_results(project_with_sources):
    """Recreated organelles carry no patches, so cached labels are stale.

    The in-memory patch lists must go with the labels: otherwise a later run
    of the same label finds no registry entry and appends to the leftovers.
    """
    p: Project = project_with_sources
    label = "0.0-0.1,-"
    p._mcs_labels[label] = {"organelles": {"mito_0015"}}
    org = p.get_organelles("mito_0015")[0]
    org._mcs[label] = {"er_9001": []}

    p.sources["synth_data"].clear_memory_cache()

    assert p._mcs_labels == {}
    assert org.mcs == {}


def test_show_domain_box_off(project_with_sources, mocker):
    p: Project = project_with_sources

    mock_util_show = mocker.patch("organelle_morphology.project.show")
    p.show(domain_box=False)

    to_show = mock_util_show.call_args[0][0]
    assert len(to_show) == 2
    assert isinstance(to_show[0], Trimesh)


def test_show_box(project_with_sources, mocker):
    p: Project = project_with_sources

    mock_util_show = mocker.patch("organelle_morphology.project.show")
    p.show(box=((0, 0, 0), (0.5, 0.5, 0.5)))

    to_show = mock_util_show.call_args[0][0]
    assert len(to_show) == 4
    assert isinstance(to_show[0], Trimesh)
    assert isinstance(to_show[1], Path3D)
    assert isinstance(to_show[2], Path3D)


def test_show_clipping_box(project_with_sources, mocker):
    p: Project = project_with_sources

    mock_util_show = mocker.patch("organelle_morphology.project.show")
    p.clipping = ((0, 0, 0), (0.5, 0.5, 0.5))
    p.show()

    to_show = mock_util_show.call_args[0][0]
    assert len(to_show) == 4
    assert isinstance(to_show[0], Trimesh)
    assert isinstance(to_show[1], Path3D)
    assert isinstance(to_show[2], Path3D)


def test_recreate_client(project):
    project.client = None
    project.recreate_client()
    assert project.client


def test_project_str(project):
    assert str(project)


def test_set_loglevel(project):
    with pytest.raises(AttributeError):
        project.set_loglevel("a")
    project.set_loglevel("CRITICAL")


def test_path(project):
    p = project.path
    assert isinstance(p, pathlib.Path)
    assert p.is_absolute()


def test_cache_settings(project_with_sources):
    cs = project_with_sources.cache_settings
    assert isinstance(cs, dict)


def test_curvature_map(project_with_sources, mocker):
    p: Project = project_with_sources
    s = project_with_sources.sources["synth_data"]
    mock_curv = mocker.patch.object(s, "calc_curvature")

    assert p.curvature_map == {"synth_data": {}}
    mock_curv.assert_called_once()


def test_clipping(project):
    assert project.clipping is None
    project._clipping = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    assert project.clipping == ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))


def test_set_clippign_wrong(project):
    with pytest.raises(ValueError):
        project.clipping = ((0.6, 0.0, 0.0), (0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        project.clipping = ((0.0, 0.6, 0.0), (0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        project.clipping = ((0.0, 0.0, 0.6), (0.5, 0.5, 0.0))

    with pytest.raises(ValueError):
        project.clipping = ((-0.1, 0.0, 0.6), (0.5, 0.5, 0.5))
    with pytest.raises(ValueError):
        project.clipping = ((0.1, 0.0, 0.6), (0.5, 0.5, 1.5))

    with pytest.raises(ValueError):
        project.clipping = ((0.1, 0.0, 0.6), (0.5, 0.5, 0.5, 0.4))
    with pytest.raises(ValueError):
        project.clipping = ((0.1, 0.0), (0.5, 0.5, 0.4))


def test_set_clipping(project_with_sources, mocker):
    p = project_with_sources
    s = project_with_sources.sources["synth_data"]
    mock_clear_cache = mocker.patch.object(s, "clear_memory_cache")
    p.clipping = ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5))

    assert np.all(p.clipping == ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)))
    assert isinstance(p.clipping, np.ndarray)
    mock_clear_cache.assert_called_once()


def test_set_simplify(project_with_sources, mocker):
    p = project_with_sources
    s = project_with_sources.sources["synth_data"]
    mock_clear_cache = mocker.patch.object(s, "clear_memory_cache")
    p.simplify = 0.0

    assert p.simplify == 0.0
    mock_clear_cache.assert_called_once()


def test_set_simplify_unchanged_keeps_caches(project_with_sources, mocker):
    p = project_with_sources
    s = project_with_sources.sources["synth_data"]
    s.cache["test"] = "test_content"
    s_cache = s.cache
    mock_clear_cache = mocker.spy(s, "clear_memory_cache")

    p.simplify = p.simplify

    mock_clear_cache.assert_not_called()
    assert s._cache is s_cache
    assert s_cache["test"] == "test_content"


def test_set_simplify_invalidates_cached_meshes(project_with_sources):
    """Cached meshes are keyed on simplify (see #20); a change must
    invalidate them so re-computation reflects the new value."""
    p = project_with_sources
    s = p.sources["synth_data"]
    n_simplified = len(s.meshes[1].compute().vertices)

    p.simplify = 0.0

    assert "-0.0/" in s.cache.cache_name
    n_full = len(s.meshes[1].compute().vertices)
    assert n_full >= n_simplified


def test_organelles(project_with_sources):
    orgs = project_with_sources.organelles
    assert len(orgs) == 19


def test_organelle_ids(project_with_sources):
    org_ids = project_with_sources.organelle_ids
    assert len(org_ids) == 19


def test_get_organelles(project_with_sources, mocker):
    p = project_with_sources
    s = project_with_sources.sources["synth_data"]
    mock_getter = mocker.patch.object(s, "get_organelles")

    p.get_organelles()
    mock_getter.assert_called_once()

    mock_getter.reset_mock()
    p.get_organelles("")
    mock_getter.assert_called_once()

    mock_getter.reset_mock()
    p.get_organelles([""])
    mock_getter.assert_called_once()

    mock_getter.reset_mock()
    p.get_organelles(["mito*", "er*"])
    assert mock_getter.call_count == 2

    mock_getter.reset_mock()
    p.permanent_blacklist = {"mito*"}
    p.get_organelles("mito*")
    mock_getter.assert_not_called()


def test_get_organelle_ids(project_with_sources, mocker):
    p = project_with_sources
    s = project_with_sources.sources["synth_data"]
    mock_getter = mocker.patch.object(s, "get_organelle_ids")

    p.get_organelle_ids()
    mock_getter.assert_called_once()

    mock_getter.reset_mock()
    p.get_organelle_ids("")
    mock_getter.assert_called_once()

    mock_getter.reset_mock()
    p.get_organelle_ids([""])
    mock_getter.assert_called_once()

    mock_getter.reset_mock()
    p.get_organelle_ids(["mito*", "er*"])
    assert mock_getter.call_count == 2

    mock_getter.reset_mock()
    p.permanent_blacklist = {"mito*"}
    p.get_organelle_ids("mito*")
    mock_getter.assert_not_called()


def test_clear_caches(project_with_sources, mocker):
    p = project_with_sources
    s = project_with_sources.sources["synth_data"]
    s_cache = s.cache
    s_cache["test"] = "test_content"
    s_cache.clear_memory_cache()
    assert s._cache is not None
    mock_source_reset = mocker.spy(s, "clear_memory_cache")

    p.clear_caches()
    mock_source_reset.assert_called_once()
    assert s._cache is None
    # disk cache still there, populates mem cache
    assert s_cache["test"] == "test_content"

    p.clear_caches(clear_disk=True)
    assert "test" in s_cache
    assert "test" not in s.cache


def test_stat_stats(project, mocker):
    assert project.get_record_stats() == {}

    stat = Record(mocker.sentinel, mocker.sentinel, project=project)
    project.registry.add(stat)

    assert project.get_record_stats()["_Sentinel"] == 1


def test_blacklist_by_volume_clear(project_with_sources):
    p = project_with_sources
    assert len(p.organelles) == 19

    # Assign mock volumes (all test volumes are NaN)
    for o in p.organelles:
        vol = 500.0 if o.id in ["mito_0003", "mito_0002"] else 1000.0
        object.__setattr__(o.mesh_properties, "volume", vol)

    p.blacklist_by_volume(900)
    assert len(p.organelles) == 17
    assert all([o in ["mito_0003", "mito_0002"] for o in p.permanent_blacklist])

    p.clear_blacklist()
    assert len(p.organelles) == 19


def test_blacklist_by_id(project_with_sources):
    p = project_with_sources
    all_ids = {o.id for o in p.organelles}
    assert len(all_ids) == 19

    # Blacklist a single organelle and a list of organelles
    p.blacklist_by_id("mito_0002")
    p.blacklist_by_id(["mito_0003", "mito_0004"])

    assert {"mito_0002", "mito_0003", "mito_0004"}.issubset(p.permanent_blacklist)
    assert len(p.organelles) == len(all_ids) - 3

    p.clear_blacklist()
    assert len(p.organelles) == 19


def test_project_from_args(mocker, tmp_path):
    """Test creating a project from command line arguments."""
    test_args = mocker.Mock()
    test_args.workers = 4
    test_args.threads = 2
    test_args.data = tmp_path / "test_data"
    test_args.projectpath = tmp_path / "test_project"
    test_args.mpi = False
    test_args.loglevel = "INFO"

    mocker.patch("argparse.ArgumentParser.parse_args", return_value=test_args)

    mock_cluster = mocker.Mock()
    mock_client = mocker.Mock()
    mock_local_cluster = mocker.patch(
        "organelle_morphology.project.LocalCluster", return_value=mock_cluster
    )
    mock_client_constructor = mocker.patch(
        "organelle_morphology.project.Client", return_value=mock_client
    )
    mocker.patch("organelle_morphology.project.Project.__init__", return_value=None)

    project, data_path = Project.from_args()

    assert project is not None
    assert data_path == tmp_path / "test_data"

    mock_local_cluster.assert_called_once_with(n_workers=4, threads_per_worker=2)
    mock_client_constructor.assert_called_once_with(mock_cluster)


def test_project_from_args_mpi(mocker, tmp_path):
    """Test creating a project from command line arguments with MPI support."""
    test_args = mocker.Mock()
    test_args.workers = 4
    test_args.threads = 2
    test_args.data = tmp_path / "test_data"
    test_args.projectpath = tmp_path / "test_project"
    test_args.mpi = True
    test_args.loglevel = "INFO"

    mocker.patch("argparse.ArgumentParser.parse_args", return_value=test_args)

    mock_initialize = mocker.patch("dask_mpi.initialize")

    mock_client = mocker.Mock()
    mock_client_constructor = mocker.patch(
        "organelle_morphology.project.Client", return_value=mock_client
    )

    mocker.patch("organelle_morphology.project.Project.__init__", return_value=None)

    project, data_path = Project.from_args()

    assert project is not None
    assert data_path == tmp_path / "test_data"

    mock_initialize.assert_called_once_with(nthreads=2)
    mock_client_constructor.assert_called_once_with()
