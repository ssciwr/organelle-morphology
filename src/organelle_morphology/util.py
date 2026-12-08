import logging
import pickle
import time
from collections import defaultdict, deque
from pathlib import Path
from typing import Iterable, Optional

import igl
import matplotlib as mpl
import networkx
import numpy as np
import trimesh
import xdg
from dask.base import compute
from dask.delayed import Delayed, delayed
from trimesh import Trimesh

logger = logging.getLogger(__name__)
CACHE_DIR = xdg.xdg_cache_home() / "organelle_morphology"


class Disk_Store:
    def __init__(self, cache_name: str, cache_root: Path, mem_cache: dict):
        self.cache_root = cache_root
        self.cache_name = cache_name
        self.path: Path = cache_root / cache_name
        self.mem_cache = mem_cache
        if not self.path.exists():
            self.path.mkdir(parents=True)

    def __setitem__(self, key, value):
        with open(self.path / str(key), "wb") as f:
            pickle.dump(value, f)

    def __getitem__(self, key):
        try:
            with open(self.path / str(key), "rb") as f:
                value = pickle.load(f)
            self.mem_cache[key] = value
            return value
        except FileNotFoundError as e:
            raise KeyError(f"Key: {key} not found in {self.path}!") from e

    def __contains__(self, key):
        return (self.path / str(key)).exists()

    def __len__(self):
        return len(list(self.path.iterdir()))

    def _unlink_with_retry(
        self, path: Path, attempts: int = 20, delay: float = 0.1
    ) -> None:
        """Unlink a cache file, retrying briefly while it is still locked.

        Windows refuses to delete files that are still open by another process
        (``WinError 32``). Persisted mesh loads can still be running on dask
        workers when the cache is cleared, so give them a moment to finish.
        """
        for attempt in range(attempts):
            try:
                path.unlink()
                return
            except PermissionError:
                if attempt == attempts - 1:
                    raise
                logger.debug(f"Retrying unlink of locked cache file: {path}")
                time.sleep(delay)

    def __delitem__(self, key):
        self._unlink_with_retry(self.path / str(key))

    def clear(self):
        for f in self.path.iterdir():
            self._unlink_with_retry(f)
        if self.path.exists():
            logger.debug(f"Removing cachedir: {self.path}")
            self.path.rmdir()
        for dir in self.path.parents:
            if dir == self.cache_root:
                break
            try:
                logger.debug(f"Trying to remove cacheparent: {dir}")
                dir.rmdir()
            except OSError:
                break

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return default


class Cache:
    def __init__(
        self,
        cache_name: str,
        disk=True,
        cache_root: Optional[Path] = None,
    ):
        """Cache supporting memory and disk storages

        Args:
            cache_name: Unique identifier for this cache. Must consist of four
                levels like cache_project_name/type/compression_level/clipping
            disk: Whether disk storage for this cache is used
            cache_root: Where the cache is saved on disk if disk storage
                is enabled. The default, None, uses the xdg_cache_home.
        """
        self.cache_name = cache_name
        self.stores: list = [{}]
        self.disk = disk
        self.cache_root = cache_root if cache_root else CACHE_DIR
        if disk:
            self.stores.append(
                Disk_Store(self.cache_name, self.cache_root, self.stores[0])
            )

    def __setitem__(self, key, value):
        for store in self.stores:
            store[key] = value

    def __getitem__(self, key):
        error = None
        for store in self.stores:
            try:
                return store[key]
            except KeyError as e:
                error = e
                pass
        raise KeyError(f"Key {key} not in cache! {error}")

    def __contains__(self, key):
        for store in self.stores:
            if key in store:
                return True
        return False

    def __len__(self):
        return len(self.stores[0])

    def __delitem__(self, key):
        for store in self.stores:
            del store[key]

    def clear_all(self):
        """Deletes all caches, in memory and on disk"""
        for store in self.stores:
            store.clear()

    def clear_disk_cache(self):
        """Delete this cache from disk.
        Does nothing if it was not saved to disk.
        """
        if not self.disk:
            self.stores.append(
                Disk_Store(self.cache_name, self.cache_root, self.stores[0])
            )
        ds: Disk_Store = self.stores.pop(-1)
        ds.clear()
        self.disk = False

    def clear_memory_cache(self):
        """Clear the memory cache. Other caches (disk) remain untouched"""
        self.stores[0].clear()


@delayed
def measure_gaussian_curvature_delayed(tmesh: Trimesh, radius: float):
    """Return curvature of mesh normalized by the circle area or radius"""
    # Original trimesh implementation does not divide by number of verts
    # curvature_vertices = trimesh.curvature.discrete_mean_curvature_measure(
    #     tmesh, tmesh.vertices, radius=radius
    # )
    # curvature_vertices = discrete_mean_curvature_measure(
    #     tmesh, tmesh.vertices, radius=radius
    # )
    curvature_vertices = discrete_gaussian_curvature_measure(
        tmesh, tmesh.vertices, radius=radius
    )

    return curvature_vertices


#: Neutral color of un-coloured display meshes.
BACKGROUND_RGBA = np.array([100, 100, 100, 255], dtype=np.uint8)


def to_rgba(color) -> np.ndarray:
    """Coerce one color to a ``uint8`` RGBA row.

    Accepts RGB or RGBA, either as 0-255 integers or as 0-1 floats (e.g. a
    matplotlib colormap entry), and CSS-style strings such as ``"#1f77b4"``
    or ``"red"``. An RGB color gets an opaque alpha channel. Explicit
    ``uint8`` conversion is required because trimesh reads float colors
    through its ``face_colors`` setter as 0-1 values, which would turn an RGB
    0-255 triple into a clipped white.

    Args:
        color: A single color, length 3 or 4, or a color string.

    Returns:
        np.ndarray: ``(4,)`` array of ``uint8``.
    """
    if isinstance(color, str):
        rgba = np.asarray(mpl.colors.to_rgba(color), dtype=np.float64)
        return np.clip(np.rint(rgba * 255.0), 0, 255).astype(np.uint8)
    arr = np.asarray(color, dtype=np.float64).reshape(-1)
    if arr.size not in (3, 4):
        raise ValueError(f"Expected an RGB or RGBA color, got {arr.size} values")
    # Decide the scale before appending alpha: a 255 alpha would otherwise
    # make a 0-1 triplet look like a 0-255 color.
    if arr.max(initial=0.0) <= 1.0:
        arr = arr * 255.0
    if arr.size == 3:
        arr = np.append(arr, 255.0)
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


def to_rgba_array(colors) -> np.ndarray:
    """Coerce an ``(n, 3)`` or ``(n, 4)`` color array to ``uint8`` RGBA."""
    colors = np.asarray(colors, dtype=np.float64)
    if colors.ndim != 2 or colors.shape[1] not in (3, 4):
        raise ValueError(
            f"Expected an (n, 3) or (n, 4) color array, got {colors.shape}"
        )
    if colors.shape[1] == 3:
        colors = np.concatenate([colors, np.full((len(colors), 1), 255.0)], axis=1)
    if colors.max(initial=0.0) <= 1.0:
        colors = colors * 255.0
    return np.clip(np.rint(colors), 0, 255).astype(np.uint8)


# The display helpers below never modify their input mesh. They work on a
# copy because the input is often the persisted mesh held by the source mesh
# cache: mutating it would leak colors into meshes returned by later, unrelated
# views (and into `color=0` exports).


@delayed
def reset_color_delayed(tmesh, color=None):
    """Copy ``tmesh`` and paint all its faces with one color.

    The default is the neutral background color. Face colors (not vertex
    colors) are used so that per-patch colors stay crisp: vertex colors are
    interpolated across triangles, which smears a patch into its non-member
    neighbours.
    """
    tmesh = tmesh.copy()
    face_colors = np.empty((len(tmesh.faces), 4), dtype=np.uint8)
    face_colors[:] = BACKGROUND_RGBA if color is None else to_rgba(color)
    tmesh.visual.face_colors = face_colors
    return tmesh


@delayed
def color_delayed_trimesh_vertices(tmesh, vertices, color):
    """Copy ``tmesh`` and color the given vertices."""
    tmesh = tmesh.copy()
    tmesh.visual.vertex_colors[vertices] = to_rgba(color)
    return tmesh


@delayed
def color_delayed_trimesh_faces(tmesh, faces, color):
    """Copy ``tmesh`` and color the given faces (per-face, not per vertex)."""
    faces = np.asarray(faces, dtype=np.int64)
    tmesh = tmesh.copy()
    if faces.size == 0:
        return tmesh
    face_colors = np.array(tmesh.visual.face_colors, dtype=np.uint8)
    face_colors[faces] = to_rgba(color)
    tmesh.visual.face_colors = face_colors
    return tmesh


_PATCH_PALETTE: Optional[np.ndarray] = None


def patch_palette() -> np.ndarray:
    """Return the qualitative palette used for MCS patches (RGBA, ``uint8``).

    Combines ``tab20``, ``tab20b`` and ``tab20c`` and drops low-saturation
    entries. ``tab20`` itself contains two greys (indices 14 and 15), which
    are nearly invisible on the grey un-coloured mesh; filtering by
    saturation removes those.
    """
    global _PATCH_PALETTE
    if _PATCH_PALETTE is not None:
        return _PATCH_PALETTE
    colors = []
    for name in ("tab20", "tab20b", "tab20c"):
        cmap = mpl.colormaps[name]
        for index in range(cmap.N):
            rgba = np.asarray(cmap(index), dtype=np.float64)
            high, low = rgba[:3].max(), rgba[:3].min()
            saturation = 0.0 if high <= 0.0 else (high - low) / high
            if saturation < 0.35:
                continue
            colors.append(rgba)
    _PATCH_PALETTE = to_rgba_array(colors)
    return _PATCH_PALETTE


def _patch_face_owners(n_faces: int, faces_per_patch) -> np.ndarray:
    """Map each face to the first patch that claims it (``-1`` if none).

    Patches are connected sets of *sub*-faces of the mesh, so adjacent
    patches can share a parent face. Rendering cannot show two colors on one
    face; assigning it to the first claiming patch makes the choice
    deterministic and independent of the color loop order.
    """
    owner = np.full(n_faces, -1, dtype=np.int64)
    for index, faces in enumerate(faces_per_patch):
        faces = np.asarray(faces, dtype=np.int64)
        if faces.size == 0:
            continue
        free = owner[faces] < 0
        owner[faces[free]] = index
    return owner


def _greedy_patch_colors(
    faces: np.ndarray,
    n_vertices: int,
    owner: np.ndarray,
    n_patches: int,
    n_colors: int,
) -> np.ndarray:
    """Assign palette indices so edge-adjacent patches differ where possible."""
    if n_patches == 0:
        return np.empty(0, dtype=np.int64)
    faces = np.asarray(faces, dtype=np.int64)
    if len(faces) == 0:
        return np.zeros(n_patches, dtype=np.int64)

    edge_faces = np.concatenate(
        [faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]], axis=0
    )
    edge_owners = np.tile(owner, 3)
    lo = edge_faces.min(axis=1)
    hi = edge_faces.max(axis=1)
    keys = lo * max(n_vertices, 1) + hi
    order = np.argsort(keys, kind="stable")
    keys = keys[order]
    edge_owners = edge_owners[order]
    same = keys[1:] == keys[:-1]
    first = edge_owners[:-1][same]
    second = edge_owners[1:][same]
    valid = (first >= 0) & (second >= 0) & (first != second)

    neighbors: list[set[int]] = [set() for _ in range(n_patches)]
    for a, b in zip(first[valid].tolist(), second[valid].tolist()):
        neighbors[a].add(b)
        neighbors[b].add(a)

    n_colors = max(n_colors, 1)
    colors = np.zeros(n_patches, dtype=np.int64)

    for patch in range(n_patches):
        used = {colors[other] for other in neighbors[patch] if other < patch}
        # Start at a per-patch entry rather than always at 0: isolated patches
        # have no neighbors to avoid, and would otherwise all share one color.
        color = patch % n_colors
        if len(used) >= n_colors:
            colors[patch] = patch % n_colors
        else:
            while color in used:
                color = (color + 1) % n_colors
            colors[patch] = color
    return colors


#: Minimum painted share of a patch's parent faces for it to be rendered.
#:
#: Patches are classified on sub-faces (up to 1/64 of a face) but rendered by
#: painting whole parent faces. A patch that covers only a tiny corner of its
#: faces would otherwise be drawn as a whole face of its own color, which is
#: exactly the speckle that makes such a view unreadable. Analysis keeps every
#: patch (no minimum size by design); this only decides what is drawn.
MIN_PATCH_RENDER_SHARE = 0.25


@delayed
def color_delayed_trimesh_patches(
    tmesh,
    faces_per_patch,
    patch_areas=None,
    palette=None,
    min_footprint_share: float = MIN_PATCH_RENDER_SHARE,
):
    """Copy ``tmesh`` and color each MCS patch with its own face color.

    Patches are colored per face, not per vertex: vertex colors are
    interpolated across triangles, so painting the vertices of a patch's
    faces smears the patch into every neighbouring face that reuses one of
    those vertices. Neighbouring patches receive different palette entries
    (greedy edge coloring with a rotating start), and the excluded grey
    entries of ``tab20`` are never used.

    Shared vertices are then split (``unmerge_vertices``) so the per-face
    colors survive formats without a per-face color concept (glTF/GLB, which
    the marimo viewer and ``scene.export`` use). Without the split the
    exporter averages the colors of the faces meeting at a vertex and
    reintroduces the gradient borders that per-face coloring avoids.

    Args:
        tmesh (Trimesh): Mesh to color. Not modified.
        faces_per_patch (list[np.ndarray]): Face indices per patch. Faces
            claimed by several patches take the color of the first patch.
        patch_areas: Optional area per patch. When given, patches whose area
            covers less than ``min_footprint_share`` of their parent faces
            are not drawn (their whole-face footprint would misrepresent
            them).
        palette: Optional (n, 3) or (n, 4) color palette; defaults to
            :func:`patch_palette`.
        min_footprint_share: Minimum ``patch area / parent face area`` for a
            patch to be drawn. ``0`` draws every patch.

    Returns:
        Trimesh: An independent, face-colored copy with unmerged vertices.
    """
    tmesh = tmesh.copy()
    if palette is None:
        palette = patch_palette()
    else:
        palette = to_rgba_array(palette)
    faces_per_patch = [np.asarray(faces, dtype=np.int64) for faces in faces_per_patch]
    if patch_areas is not None:
        areas = np.asarray(patch_areas, dtype=np.float64)
        footprints = np.array(
            [tmesh.area_faces[faces].sum() for faces in faces_per_patch]
        )
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.divide(
                areas,
                footprints,
                out=np.ones_like(areas),
                where=footprints > 0.0,
            )
        keep = share >= min_footprint_share
        faces_per_patch = [faces for faces, draw in zip(faces_per_patch, keep) if draw]
    owner = _patch_face_owners(len(tmesh.faces), faces_per_patch)
    colors = _greedy_patch_colors(
        tmesh.faces,
        len(tmesh.vertices),
        owner,
        len(faces_per_patch),
        len(palette),
    )
    face_colors = np.array(tmesh.visual.face_colors, dtype=np.uint8)
    owned = owner >= 0
    face_colors[owned] = palette[colors[owner[owned]]]
    tmesh.visual.face_colors = face_colors
    tmesh.unmerge_vertices()
    return tmesh


@delayed
def color_delayed_trimesh_rgba(
    tmesh: Trimesh,
    values,
    vmin: float,
    vmax: float,
    log=True,
) -> Trimesh:
    cm = mpl.colormaps["RdBu"].copy().reversed()
    cm.set_extremes(under=(1, 0, 1, 1), over=(0, 1, 0, 1))
    if log:
        norm = mpl.colors.SymLogNorm(
            linthresh=0.0001, linscale=0.1, base=10, vmin=vmin, vmax=vmax
        )
    else:
        norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    colors = to_rgba_array(cm(norm(values)))
    tmesh = tmesh.copy()
    tmesh.visual.face_colors = (0, 0, 0, 0)
    tmesh.visual.vertex_colors = colors
    return tmesh


@delayed
def color_delayed_trimesh(tmesh: Trimesh, color, transp: bool) -> Trimesh:
    """
    Apply color and transparency to a copy of a trimesh.

    Args:
        tmesh (Trimesh): The trimesh to color. Not modified.
        color: The color scheme to apply. If 1, a random color per mesh is
            used. If 2, viridis colormap is used. If less than 0, tab20
            colormap is used with the absolute value as index. Any other
            value (hex string, RGB/RGBA sequence) is used as an explicit
            face color.
        transp (bool): If True, sets face colors' alpha channel to 100.

    Returns:
        Trimesh: The colored and potentially transparent trimesh.
    """
    tmesh = tmesh.copy()
    if color:
        if isinstance(color, (int, np.integer)):
            if color == 1:
                face_colors = to_rgba_array(
                    np.tile(trimesh.visual.random_color(), (len(tmesh.faces), 1))
                )
            elif color == 2:
                viridis = mpl.colormaps.get("viridis")
                face_colors = to_rgba_array(viridis.resampled(len(tmesh.faces)).colors)
            elif color < 0:
                cm = mpl.colormaps.get("tab20")
                face_colors = to_rgba_array(
                    np.tile(cm.colors[-color % 20], (len(tmesh.faces), 1))
                )
            else:
                face_colors = np.array(tmesh.visual.face_colors, dtype=np.uint8)
        else:
            face_colors = np.tile(to_rgba(color), (len(tmesh.faces), 1))
        if transp:
            face_colors[:, 3] = 100
        tmesh.visual.face_colors = face_colors
    elif transp:
        face_colors = np.array(tmesh.visual.face_colors, dtype=np.uint8)
        face_colors[:, 3] = 100
        tmesh.visual.face_colors = face_colors

    return tmesh


def _weld_fragments(tmesh: Trimesh, resolution: Optional[Iterable[float]] = None):
    """Weld coincident vertices of concatenated mesh fragments.

    Seam vertices of neighboring chunk fragments carry float noise from
    scaling to physical coordinates; welding in voxel units merges noise
    well below 0.01 voxel without ever collapsing distinct vertices,
    which are spaced half a voxel apart (#20). Vertices are scaled back
    onto the original coordinate grid afterwards.

    If no resolution is supplied, an exact weld is performed.
    """
    weld_kwargs = dict(merge_tex=True, merge_norm=True, digits_norm=2, digits_uv=2)
    if resolution is None:
        tmesh.merge_vertices(**weld_kwargs)
        return

    # per-axis scaling: the resolution may be anisotropic
    scaling = np.asarray(resolution, dtype=np.float64)
    tmesh.vertices = tmesh.vertices / scaling
    tmesh.merge_vertices(digits_vertex=2, **weld_kwargs)
    tmesh.vertices = tmesh.vertices * scaling


@delayed
def merge_delayed_trimeshes(
    tmeshes: list[Trimesh],
    resolution: Optional[Iterable[float]] = None,
    weld: bool = True,
):
    tmesh = Trimesh()
    for mesh in tmeshes:
        tmesh += mesh
    if weld:
        _weld_fragments(tmesh, resolution)
    return tmesh


@delayed
def export_delayed_trimesh(tmesh: Trimesh, file: Path):
    if len(tmesh.vertices) > 0:
        tmesh.export(file)


@delayed
def merge_mesh_dict_values(d: dict, resolution: Optional[Iterable[float]] = None):
    meshes = list(d.values())
    tmesh = Trimesh()

    for mesh in meshes:
        tmesh += mesh
    _weld_fragments(tmesh, resolution)
    return tmesh


def _decimate_quadric(mesh: Trimesh, max_m: int) -> Optional[Trimesh]:
    """Decimate a trimesh with libigl's quadric-error edge collapse (qslim).

    libigl enforces the link condition, so collapses that would create
    non-manifold topology are rejected and the topology of the input mesh is
    preserved. Returns None if the mesh cannot be decimated or if the target
    face count is not reached (partial decimation).
    """
    vertices = np.asfortranarray(np.asarray(mesh.vertices, dtype=np.float64))
    faces = np.asfortranarray(np.asarray(mesh.faces, dtype=np.int32))
    try:
        new_vertices, new_faces, _, _ = igl.qslim(vertices, faces, max_m)
    except Exception:
        logger.debug("igl.qslim failed", exc_info=True)
        return None

    if np.ndim(new_faces) != 2 or not (0 < len(new_faces) <= max_m):
        # empty result (decimation refused) or target not reached
        return None

    return Trimesh(new_vertices, new_faces, process=False)


def _decimation_is_sound(mesh: Trimesh, require_closed: bool, orig_euler: int) -> bool:
    """Acceptance fence for a decimated mesh.

    The result must not contain degenerate or duplicate faces. If the input
    was watertight, the result must also be watertight, winding consistent
    and have the same Euler number. Open inputs (e.g.
    organelles cut by the clipping plane) stay open and are not checked for
    closure.
    """
    faces = np.asarray(mesh.faces)
    if faces.shape[0] == 0:
        return False

    # no degenerate faces (repeated vertex index or zero area)
    repeated_index = (
        (faces[:, 0] == faces[:, 1])
        | (faces[:, 1] == faces[:, 2])
        | (faces[:, 0] == faces[:, 2])
    ).any()
    if repeated_index or not np.all(mesh.area_faces > 0):
        return False

    # no duplicate faces
    if len(np.unique(np.sort(faces, axis=1), axis=0)) != faces.shape[0]:
        return False

    if require_closed:
        return bool(
            mesh.is_watertight
            and mesh.is_winding_consistent
            and mesh.euler_number == orig_euler
        )
    return True


def simplify_mesh(mesh, factor=0.1):
    """Try to simplify a trimesh object.

    The mesh is decimated with libigl's quadric error metric (`igl.qslim`),
    with `factor` being the fraction of faces to remove. Small meshes with
    less than 20 vertices are returned unchanged.

    A decimated mesh is only accepted if it keeps the volume within +-10%,
    and, if the input mesh was watertight, if it is still watertight,
    winding consistent and has an unchanged Euler number and no degenerate
    or duplicate faces. Meshes that are open as input (e.g. organelles cut
    by the clipping plane) stay open and are never forced closed. If a check
    fails, the decimation is retried with a reduced factor. In case of
    failure the original mesh is returned.
    """
    # don't bother with small meshes:
    if mesh.vertices.shape[0] < 20:
        return mesh

    orig_n_faces = mesh.faces.shape[0]
    orig_vol = mesh.volume
    orig_euler = mesh.euler_number
    require_closed = mesh.is_watertight

    for _ in range(10):
        max_m = int(round((1.0 - factor) * orig_n_faces))

        if max_m < 4:
            # too simplified
            factor = factor * 0.8
            continue

        new_mesh = _decimate_quadric(mesh, max_m)

        if new_mesh is None or len(new_mesh.vertices) <= 8:
            # decimation failed or too simplified
            factor = factor * 0.8

        elif orig_vol and abs(new_mesh.volume - orig_vol) > abs(orig_vol) * 0.1:
            # too much volume change
            factor = factor * 0.8

        elif not _decimation_is_sound(new_mesh, require_closed, orig_euler):
            # decimation broke the mesh; back off and retry
            factor = factor * 0.8

        else:
            # success
            mesh = new_mesh
            break

    else:
        logger.warning(
            f"Could not simplify mesh ({orig_n_faces} faces, factor {factor}), "
            "returning the original mesh"
        )

    return mesh


def get_neighboring_chunks(index: tuple[int, ...], shape: tuple[int, ...]):
    """Get all indeces of a give index within a defined matrix.

    Args:
        index: 3d index, get neighbors of this index
        shape: 3d shape of the matrix
    """
    neighbors = []
    x, y, z = index
    dim_x, dim_y, dim_z = shape

    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if dx == 0 and dy == 0 and dz == 0:
                    continue

                nx, ny, nz = x + dx, y + dy, z + dz

                if 0 <= nx < dim_x and 0 <= ny < dim_y and 0 <= nz < dim_z:
                    neighbors.append((nx, ny, nz))

    return neighbors


def sample_skeleton(skeleton, path_sample_dist: float = 0.1):
    # the sample points are points along the skeleton arms
    # and the reference points are the vertices of the skeleton from which
    # these samples have been generated. we need these to later calculate
    # the normal vector for the plane which will intersect our mesh
    sampled_path = []
    reference_point = []
    for edge in skeleton.edges:
        edge_len = np.linalg.norm(
            np.array(skeleton.vertices[edge[0]]) - np.array(skeleton.vertices[edge[1]])
        )

        if edge_len > path_sample_dist:
            p1 = np.array(skeleton.vertices[edge[0]])
            p2 = np.array(skeleton.vertices[edge[1]])

            # find number of points to add between the two vertices
            n_points = np.ceil(edge_len / path_sample_dist).astype(int)
            factors = np.linspace(0, 1, n_points)

            # Compute the interpolated points
            interpolated_points = (1 - factors[:, np.newaxis]) * p1 + factors[
                :, np.newaxis
            ] * p2
            sampled_path.extend(interpolated_points)
            reference_point.append(p1)

    if len(sampled_path) == 0:
        sampled_path.append(np.array(skeleton.vertices[0]))
        reference_point.append(np.array(skeleton.vertices[0]))

    sampled_path = np.asarray(sampled_path)
    reference_point = np.asarray(reference_point)
    _sampled_skeleton = sampled_path, reference_point
    return _sampled_skeleton


def get_skeleton_info(skeleton) -> dict:
    """Summarize a skeleton graph and its radius information.

    Returns an empty dict when the skeleton has no graph nodes, so callers can
    skip recording it instead of constructing invalid statistics. A graph with
    nodes but no edges (a single-vertex skeleton) is valid and reports zero
    lengths rather than NaN.

    ``skeleton.radius`` is a one-dimensional array of per-node radii. Taking
    ``radius[0]`` would reduce it to the first node only, yielding a wrong mean
    and always a standard deviation of zero.
    """
    skeleton_info = {}
    graph = skeleton.get_graph()
    if len(graph.nodes) == 0:
        return skeleton_info

    skeleton_info["num_nodes"] = len(graph.nodes)
    skeleton_info["num_branch_points"] = len(
        [node for node, degree in graph.degree() if degree > 2]
    )
    skeleton_info["end_points"] = len(
        [node for node, degree in graph.degree() if degree == 1]
    )

    lengths = [d["weight"] for u, v, d in graph.edges(data=True)]
    skeleton_info["total_length"] = float(np.sum(lengths))
    if lengths:
        skeleton_info["longest_path"] = networkx.dag_longest_path_length(graph)
        skeleton_info["mean_length"] = float(np.mean(lengths))
        skeleton_info["std_length"] = float(np.std(lengths))
    else:
        skeleton_info["longest_path"] = 0.0
        skeleton_info["mean_length"] = 0.0
        skeleton_info["std_length"] = 0.0

    try:
        radii = np.asarray(skeleton.radius, dtype=float).ravel()
    except (AttributeError, ValueError):
        radii = np.array([])
    if radii.size:
        skeleton_info["mean_radius"] = float(np.mean(radii))
        skeleton_info["std_radius"] = float(np.std(radii))
    else:
        skeleton_info["mean_radius"] = np.nan
        skeleton_info["std_radius"] = np.nan
    return numpy_to_python(skeleton_info)


def merge_meshes(
    meshes: Iterable[Delayed],
    color=None,
    transp=False,
    resolution: Optional[Iterable[float]] = None,
    weld: bool = True,
) -> Delayed:
    """Merges delayed meshes into one delayed Mesh object

    Vertices coincident within the weld tolerance are merged, so meshes
    meeting at a shared seam are connected correctly. If the voxel size
    (`resolution`, micrometers per voxel, per axis) is given, welding is
    done in voxel units (see `_weld_fragments`), otherwise exactly.

    ``color`` follows :func:`color_delayed_trimesh`: an integer scheme, or an
    explicit hex/RGB(A) value applied to every mesh.

    Welding ignores colors and keeps the first of a group of coincident
    vertices, so it must be disabled (``weld=False``) for display scenes that
    carry per-face or per-patch colors; otherwise touching organelles swap
    colors exactly at their contact sites. Display meshes also split vertices
    per face for glTF export, which welding would undo.
    """

    meshes = list(meshes)
    if len(meshes) == 0:
        return delayed(Trimesh())
    if color is None:
        color = 0
    if color or transp:
        meshes = [color_delayed_trimesh(m, color, transp) for m in meshes]

    batch_size = 1000
    while len(meshes) > 1:
        if len(meshes) <= batch_size:
            return merge_delayed_trimeshes(meshes, resolution=resolution, weld=weld)
        else:
            new_meshes = []
            for i in range(0, len(meshes), batch_size):
                batch = meshes[i : i + batch_size]
                if len(batch) == 1:
                    new_meshes.append(batch[0])
                else:
                    merged = merge_delayed_trimeshes(
                        batch, resolution=resolution, weld=weld
                    )
                    new_meshes.append(merged)
            meshes = new_meshes
    return meshes[0]


def corners_to_edges(lower, upper):
    return np.array(upper) - np.array(lower)


@delayed
def bounding_box_delayed(mesh: Trimesh):
    """Calculate the corner with the smallest and the one
    with the biggest corrdinates.

    Args:
        mesh: Trimesh

    Returns:
        min: np.ndarray, First corner
        max: np.ndarray, Second corner
    """
    min = np.min(mesh.vertices, axis=0)
    max = np.max(mesh.vertices, axis=0)
    return min, max


def block_to_coords(block, resolution, data, offset):
    """Convert block indices to spatial coordinate boundaries.

    Calculates the lower and upper corner coordinates of a block in a chunked
    data structure given the block indices, resolution, data chunks, and offset.

    Args:
        block: Tuple of integers representing block indices in each dimension
        resolution: Tuple of floats representing physical size per voxel in each dimension
        data: Dask array with chunking information
        offset: Tuple of floats representing spatial offset in each dimension

    Returns:
        tuple: Lower corner coordinates (np.ndarray) and upper corner coordinates (np.ndarray)

    Example:
        >>> block_to_coords((0, 1, 2), (0.03, 0.02, 0.1), data, [10, 20, 30])
        (array([10, 20, 30]), array([10.03, 20.02, 30.1]))
    """
    resolution = np.array(resolution)
    block_coords = [
        of + (np.cumsum(cs) * res)
        for cs, res, of in zip(data.chunks, resolution, offset)
    ]
    block_coords = [np.concat([[of], bc]) for bc, of in zip(block_coords, offset)]

    lower_corner = [block_coords[d][b] for d, b in enumerate(block)]
    upper_corner = [block_coords[d][b + 1] for d, b in enumerate(block)]

    return lower_corner, upper_corner


def show(meshes):
    """Set up a scene with proper camera settings and show it"""
    scene = trimesh.Scene()
    scene.camera.z_far = 100000
    # scene.add_geometry(trimesh.creation.axis(origin_size=10))

    if not isinstance(meshes, (list, tuple)):
        meshes = [meshes]
    print("About to compute meshes in show")
    meshes = compute(*meshes, traverse=False)
    print("Done")

    if len(meshes[0].vertices) > 0:
        scene.camera_transform = scene.camera.look_at(meshes[0].vertices[:200])

    for mesh in meshes:
        scene.add_geometry(mesh)

    # scale to make the view behave properly
    scene = scene.scaled(1 / scene.scale)
    scene.show()
    return scene


def dict_lists_to_tuples(d: dict) -> dict:
    for k, v in d.items():
        if isinstance(v, list):
            d[k] = tuple(v)
    return d


def numpy_to_python(obj):
    """Recursively convert NumPy types to Python equivalents.
    np arrays stay np arrays
    """
    if isinstance(obj, np.ndarray):
        return obj
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, dict):
        return {key: numpy_to_python(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return tuple([numpy_to_python(item) for item in obj])
    else:
        return obj


def discrete_gaussian_curvature_measure(mesh, points, radius):
    """
    Return the discrete gaussian curvature measure of a sphere.

    The discrete gaussian curvature measure is computed as detailed in
    'Restricted Delaunay triangulations and normal cycle' by Cohen-Steiner
    and Morvan.

    For each point, the measure is calculated as the mean of the vertex
    defects at all vertices within the specified radius.

    Args:
        mesh: (n, 3) float
            Points in space
        points: (n, 3) float
            Points in space
        radius: float
            The sphere radius, which can be zero if vertices
            passed are points.

    Returns:
        gaussian_curvature: (n,) float
            Discrete gaussian curvature measure.
    """

    points = np.asanyarray(points, dtype=np.float64)
    if not points.ndim == 2 and points.shape[1] == 3:
        raise ValueError("points must be (n,3)!")

    nearest = mesh.kdtree.query_ball_point(points, radius)
    gauss_curv = [mesh.vertex_defects[vertices].mean() for vertices in nearest]

    return np.asarray(gauss_curv)


class FrequencyFilter(logging.Filter):
    """Accumulate repeating log messages"""

    def __init__(self, threshold=10, burst_threshold=3, window_size=4):
        self.threshold = threshold  # Log every nth occurrence in a short period
        self.burst_threshold = (
            burst_threshold  # Emit log immediately if below this threshold
        )
        self.window_size = window_size  # Time window for counting occurrences (seconds)
        self.cache = defaultdict(lambda: {"count": 0, "queue": deque()})

    def filter(self, record):
        current_time = time.time()
        entry = self.cache[record.getMessage()]

        # Remove old entries from the queue
        n_removed = -self.burst_threshold
        while entry["queue"] and current_time - entry["queue"][0] > self.window_size:
            n_removed += 1
            entry["count"] -= 1
            entry["queue"].popleft()

        entry["count"] += 1
        entry["queue"].append(current_time)

        if entry["count"] <= self.burst_threshold:
            return True
        elif (
            entry["count"] % self.threshold == 0
            and current_time - entry["queue"][0] < self.window_size
        ):
            print(
                f"(skipped {self.threshold - self.burst_threshold} duplicate log entries)"
            )

        return False


frequency_filter = FrequencyFilter(threshold=103, burst_threshold=3, window_size=2)


def setup_logging(loglevel: str = "INFO", log_file: Optional[Path] = None):
    """Configure the root logger for the entire application

    Args:
        loglevel: The logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional path to log file. If None, logs only to console.
    """
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, loglevel.upper()))
    root_logger.handlers.clear()

    # Create formatters
    console_formatter = logging.Formatter("%(levelname)s - %(message)s")
    file_formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(getattr(logging, loglevel.upper()))
    console_handler.setFormatter(console_formatter)
    console_handler.addFilter(frequency_filter)

    root_logger.addHandler(console_handler)

    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)

    # Controll other loggers
    logging.getLogger("asyncio").setLevel(logging.WARNING)
    logging.getLogger("MARKDOWN").setLevel(logging.WARNING)
    logging.getLogger("matplotlib").setLevel(logging.ERROR)
    logging.getLogger("embreex").setLevel(logging.ERROR)
    logging.getLogger("client").setLevel(logging.ERROR)
    logging.getLogger("charset_normalizer").setLevel(logging.ERROR)
    logging.getLogger("application").setLevel(logging.ERROR)
    logging.getLogger("trimesh").setLevel(logging.ERROR)
