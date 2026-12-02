from __future__ import annotations

import hashlib
import logging
import re
from abc import ABC
from collections import defaultdict
from dataclasses import astuple, fields, is_dataclass
from pathlib import Path, PosixPath, WindowsPath
from typing import TYPE_CHECKING, Hashable, List, Optional, Type, TypeVar

import numpy as np
import yaml

from organelle_morphology.util import numpy_to_python

if TYPE_CHECKING:
    from organelle_morphology.project import Project, ProjectMetadata
    from organelle_morphology.source import SourceMetadata

logger = logging.getLogger(__name__)


def construct_path(loader, node):
    return Path(loader.construct_scalar(node))


def represent_path(dumper: yaml.Dumper, path: Path):
    return dumper.represent_scalar(
        "tag:yaml.org,2002:python/object/apply:Path", str(path)
    )


yaml.add_constructor(
    "tag:yaml.org,2002:python/object/apply:Path",
    construct_path,
    Loader=yaml.SafeLoader,
)

yaml.add_representer(PosixPath, represent_path, Dumper=yaml.SafeDumper)
yaml.add_representer(WindowsPath, represent_path, Dumper=yaml.SafeDumper)


def represent_tuple(dumper: yaml.Dumper, data: tuple):
    return dumper.represent_sequence("tag:yaml.org,2002:python/tuple", data)


def construct_tuple(loader, node):
    return tuple(loader.construct_sequence(node))


yaml.add_representer(tuple, represent_tuple, Dumper=yaml.SafeDumper)
yaml.add_constructor(
    "tag:yaml.org,2002:python/tuple",
    construct_tuple,
    Loader=yaml.SafeLoader,
)


def array_safe_eq(a, b) -> bool:
    """Check if a and b are equal, even if they are numpy arrays"""
    if a is b:
        return True
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return a.shape == b.shape and (a == b).all()
    try:
        return a == b
    except TypeError:
        return NotImplemented


def dc_eq(dc1, dc2) -> bool:
    """Checks if two dataclasses which hold numpy arrays are equal"""
    if dc1 is dc2:
        return True
    if dc1.__class__ is not dc2.__class__:
        return NotImplemented  # better than False
    t1 = astuple(dc1)
    t2 = astuple(dc2)
    return all(array_safe_eq(a1, a2) for a1, a2 in zip(t1, t2))


# Filename stem of records saved with the stable identity digest (sha256 hex).
_STABLE_FILENAME_STEM = re.compile(r"^[0-9a-f]{64}$")


def _canonical_identity(obj):
    """Recursively convert identity metadata to a process-stable plain structure.

    Dataclasses become dicts, Paths become strings, tuples become lists and
    numpy scalars become Python scalars, so the result serializes
    deterministically (sorted-key YAML) regardless of ``PYTHONHASHSEED``.
    """
    if is_dataclass(obj) and not isinstance(obj, type):
        return {f.name: _canonical_identity(getattr(obj, f.name)) for f in fields(obj)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (tuple, list)):
        return [_canonical_identity(item) for item in obj]
    if isinstance(obj, dict):
        return {key: _canonical_identity(value) for key, value in obj.items()}
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def represent_property_block(dumper, obj):
    """Represent PropertyBlock objects with their class tag"""
    # Get the class name and module for YAML reconstruction
    class_name = obj.__class__.__name__
    module_name = obj.__class__.__module__

    # Create the tag for reconstruction
    tag = f"tag:yaml.org,2002:python/object/apply:{module_name}.{class_name}"

    # Represent the object as a sequence of key-value pairs
    data = numpy_to_python(obj.to_dict())
    return dumper.represent_mapping(tag, data)


class PropertyBlock(ABC):
    """Base class for (Meta)Data containers

    Should be subclassed into a dataclass.
    If the dataclass should hold np arrays, use
    `@dataclass(eq=False)`

    Metadata must be hashable, therefor set frozen=True and
    ensure no mutable fields are used (lists,..)

    For data belonging to an organelle, set the metadata field
    `organelle_id` to the organelle id.
    """

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        tag = (
            f"tag:yaml.org,2002:python/object/apply:{cls.__module__}.{cls.__qualname__}"
        )
        yaml.add_constructor(
            tag,
            lambda loader, node, _cls=cls: PropertyBlock.yaml_constructor(
                loader, node, _cls
            ),
            Loader=yaml.SafeLoader,
        )

    def to_dict(self):
        return {field.name: getattr(self, field.name) for field in fields(self)}

    @staticmethod
    def yaml_constructor(loader, node, properties_class):
        """Constructor for PropertyBlock objects"""
        values = loader.construct_pairs(node)
        return properties_class(**dict(values))

    def yaml_representor(self):
        yaml.add_representer(
            self.__class__, represent_property_block, Dumper=yaml.SafeDumper
        )

    def __eq__(self, other):
        return dc_eq(self, other)


AnyPropertyBlock = TypeVar("AnyPropertyBlock", bound=PropertyBlock)


class Record:
    """Record class to collect statistical data together with metadata
    throughout the project.

    Args:
        data: Data
        meta: Metadata
        project: Project, all global metadata will be generated from this
        meta_sources: SourceMetadata, only necessary if no project is given
        meta_project: ProjectMetadata, only necessary if no project is given

    Attributes:
        data: Dataclass holding the data
        meta: Dataclass holding the metadata
        name: name of data
    """

    def __init__(
        self,
        data: AnyPropertyBlock,
        meta: AnyPropertyBlock,
        project: Optional[Project],
        meta_sources: Optional[tuple[SourceMetadata]] = None,
        meta_project: Optional[ProjectMetadata] = None,
    ):
        """
        Args:
            data: dataclass inheriting from PropertyBlock, contains the data
            meta: dataclass inheriting from PropertyBlock, contains the metadata
            project: Project to gather all global meta data from
            meta_sources: SourceMetadata, only necessary if no project is given
            meta_project: ProjectMetadata, only necessary if no project is given
        """
        self.data = data
        self.meta = meta
        self.name = type(data).__name__

        if project is not None:
            self.meta_sources: tuple[SourceMetadata, ...] = tuple(  # noqa: F821
                [s.metadata for s in project.sources.values()]
            )
            self.meta_project: ProjectMetadata = project.metadata  # noqa: F821
        else:
            if meta_sources is None or meta_project is None:
                raise ValueError(
                    "Project or both of meta_sources and meta_project must be given!"
                )
            self.meta_sources = meta_sources
            self.meta_project = meta_project

        assert isinstance(self.meta, Hashable), f"meta of {self.name} must be hashable!"

    def to_dict(self):
        return {"data": self.data, "meta": self.meta, "name": self.name}

    def save_yaml(self, filename: Path):
        to_save = self.to_dict()

        array_paths = []

        # Process data fields for numpy arrays
        data_fields = fields(to_save["data"])
        data_dict = {}
        for field in data_fields:
            obj = getattr(to_save["data"], field.name)
            if isinstance(obj, np.ndarray):
                # Save array to npz file
                array_filename = filename.with_name(f"{filename.stem}_{field.name}.npz")
                np.savez_compressed(array_filename, array=obj)
                data_dict[field.name] = array_filename
                array_paths.append(array_filename)
            else:
                data_dict[field.name] = obj

        data_class = to_save["data"].__class__
        processed_data = data_class(**data_dict)

        processed_dict = {
            "data": processed_data,
            "meta": self.meta,
            "name": self.name,
            "meta_sources": self.meta_sources,
            "meta_project": self.meta_project,
        }

        processed_data.yaml_representor()
        self.meta.yaml_representor()

        if self.meta_project is not None:
            self.meta_project.yaml_representor()
        if self.meta_sources is not None:
            for ms in self.meta_sources:
                ms.yaml_representor()

        filename.parent.mkdir(exist_ok=True, parents=True)
        with open(filename, "w") as f:
            yaml.safe_dump(processed_dict, f)

    @classmethod
    def from_yaml(cls, filename: Path):
        with open(filename) as f:
            yaml_dict = yaml.safe_load(f)

        # Restore numpy arrays from files
        # Process data fields
        if hasattr(yaml_dict["data"], "__dict__"):
            data_fields = fields(yaml_dict["data"])
            for field in data_fields:
                obj = getattr(yaml_dict["data"], field.name)
                if isinstance(obj, Path) and obj.suffix == ".npz":
                    if not obj.exists():
                        obj = filename.parent / obj.name
                    try:
                        data = np.load(obj)
                        restored_array = data["array"]
                        setattr(yaml_dict["data"], field.name, restored_array)
                    except Exception as e:
                        logger.warning(f"Restoring {obj} failed!\n{e}")
                        pass  # Keep original value if restoration fails

        if not all(
            [
                k in yaml_dict
                for k in ["data", "meta", "name", "meta_sources", "meta_project"]
            ]
        ):
            raise ValueError(f"YAML file could not be parsed: {filename}")

        return cls(
            data=yaml_dict["data"],
            meta=yaml_dict["meta"],
            project=None,
            meta_sources=yaml_dict["meta_sources"],
            meta_project=yaml_dict["meta_project"],
        )

    def get_hash(self) -> str:
        """Stable, process-independent identity digest used as the filename.

        Covers the identity fields only (``name``, ``meta``, ``meta_project``,
        ``meta_sources``); ``data`` is deliberately excluded so a re-run with the
        same identity overwrites the same file. Uses sha256 over canonical
        sorted-key YAML instead of the salted built-in ``hash()``.
        """
        identity = {
            "name": self.name,
            "meta": _canonical_identity(self.meta),
            "meta_project": _canonical_identity(self.meta_project),
            "meta_sources": _canonical_identity(self.meta_sources),
        }
        canonical = yaml.safe_dump(identity, sort_keys=True, default_flow_style=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def __eq__(self, value: object, /) -> bool:
        if name := getattr(value, "name", None):
            if name != self.name:
                return False
        if meta := getattr(value, "meta", None):
            if meta != self.meta:
                return False
        if proj := getattr(value, "meta_project", None):
            if proj != self.meta_project:
                return False
        if sources := getattr(value, "meta_sources", None):
            if sources != self.meta_sources:
                return False
        # if data := getattr(value, "data"):
        #     if data != self.data:
        #         return False
        return True


class RecordRegistry:
    """
    Central registry for managing all statistical and morphological Records in a Project.
    Provides fast lookups by record type and organelle ID.
    """

    def __init__(self, project: "Project"):
        self.project = project
        self.logger = logging.getLogger(__name__)

        # Internal storage
        self._all_records: List[Record] = []
        self._records_by_type: dict[str, List[Record]] = defaultdict(list)
        self._records_by_id: dict[str, List[Record]] = defaultdict(list)

    def add(self, record: Record) -> None:
        """
        Add a new Record to the registry and index it.
        """

        assert isinstance(record.meta_sources, Hashable), (
            "source meta must be hashable!"
        )
        assert isinstance(record.meta_project, Hashable), (
            "project meta must be hashable!"
        )
        if record in self._all_records:
            self.logger.warning("Tried adding already registered record!")
            return

        self._all_records.append(record)

        # Index by the class name of the data (e.g., "McsData", "ProfileData")
        record_type = type(record.data).__name__
        self._records_by_type[record_type].append(record)

        # Index by organelle ID if available in the metadata
        if hasattr(record.meta, "organelle_id") and record.meta.organelle_id:
            self._records_by_id[record.meta.organelle_id].append(record)

    def get_all(self) -> List[Record]:
        """Return all stored records."""
        return self._all_records

    def get_by_type(self, property_type: Type[PropertyBlock] | str) -> List[Record]:
        if isinstance(property_type, str):
            return self._records_by_type.get(property_type, [])
        return [r for r in self._all_records if isinstance(r.data, property_type)]

    def get_by_organelle(self, organelle_id: str) -> List[Record]:
        """Retrieve all records associated with a specific organelle ID."""
        return self._records_by_id.get(organelle_id, [])

    def clear_record(self, record: Record):
        try:
            self._all_records.remove(record)
            self._records_by_type[type(record.data).__name__].remove(record)
            if hasattr(record.meta, "organelle_id") and record.meta.organelle_id:
                self._records_by_id[record.meta.organelle_id].remove(record)
        except ValueError:
            self.logger.warning(f"Could not unregister record {record.name}")

    def clear(self) -> None:
        """Wipes all records from the registry."""
        self._all_records.clear()
        self._records_by_type.clear()
        self._records_by_id.clear()
        self.logger.debug("Record registry cleared.")

    def summary(self) -> dict[str, int]:
        """
        Generate meta-statistics about the currently stored records.
        Replaces the old Project.get_record_stats() method.

        Returns:
            dict: Number of each Record type available.
        """
        desc = "Collected records in registry:\n"
        stat_count = defaultdict(int)
        desc += f"{'Total number of records':<25}: {len(self._all_records)}\n"

        for record in self._all_records:
            stat_count[record.name] += 1

        for stat_name, count in stat_count.items():
            desc += f"{stat_name:<23}: {count}\n"

        self.logger.info(desc)
        return dict(stat_count)

    def save_all_to_yaml(self) -> None:
        """
        Saves all records in the registry as YAML files.
        """
        for rec in self._all_records:
            dir: Path = self.project.path / "analysis" / rec.name
            dir.mkdir(exist_ok=True, parents=True)
            rec.save_yaml(dir / f"{rec.get_hash()}.yaml")

        self.logger.info(f"Saved {len(self._all_records)} records in project directory")

    def load_all_from_yaml(self) -> None:
        """
        Loads records from a YAML file and adds them to the registry.
        """

        # Only load records saved with the stable identity digest. Legacy
        # salted-hash / UUID-era files are ignored (left on disk, not migrated).
        files = [
            f
            for f in (self.project.path / "analysis").rglob("*.yaml")
            if _STABLE_FILENAME_STEM.match(f.stem)
        ]

        logger.info(f"Found {len(files)} record files.")
        count = 0
        rejected = []
        for file in files:
            try:
                self.add(Record.from_yaml(file))
                count += 1
            except (ValueError, TypeError) as e:
                # Both are schema rejections: an old MCS record lacks the now
                # required ``schema_version`` field and raises TypeError from
                # ``McsMetadata(**values)``; a stale non-MCS record can raise
                # TypeError for other missing required fields. A current-version
                # record with a bad value raises ValueError instead. Neither is
                # widened further: unrelated failures should stay visible.
                rejected.append((file, e))
                logger.warning("Rejected record file %s: %s", file, e)

        if rejected:
            details = "; ".join(f"{file}: {error}" for file, error in rejected)
            logger.warning(
                "Rejected %d record file(s) with a missing or unsupported "
                "schema: %s",
                len(rejected),
                details,
            )
        self.logger.info(f"Successfully loaded {count} records")
