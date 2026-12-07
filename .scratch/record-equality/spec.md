# Record equality & re-run replacement

Status: implemented on `fix/record-equality` (2026-12-02); all tickets resolved.

Source: GitHub issue #8 — *`Record.__eq__` ignores data and matches non-Record
objects*.

## Problem

`Record.__eq__` (`src/organelle_morphology/records.py`) uses truthy
`getattr(..., None)` guards and a commented-out `data` comparison:

- Every object lacking all of `name`/`meta`/`meta_project`/`meta_sources` falls
  through to `return True`, so `record == 0`, `record == "x"`, `record == None`
  and `record in [0]` are all `True`.
- `data` is ignored, so `RecordRegistry.add` treats a re-run with identical
  metadata but changed data as an already-registered record, logs a warning and
  keeps the **stale first result**. Concrete case:
  `calculate_random_profiles(seed=…)` stores no seed in `ProfileMetadata`, so a
  different seed produces new data under an identical identity.

`get_hash` deliberately covers only identity fields (name, meta, meta_project,
meta_sources) so a same-identity re-run overwrites the same file (issue #7
design). That identity-addressing is correct and stays unchanged; the defect is
the equality contract and the in-memory dedup that silently drops newer data.

## Decision

Separate **equality** (full content) from **identity** (filename key):

- `Record.__eq__` returns `NotImplemented` for non-`Record` values, compares
  `name`, `meta`, `meta_project`, `meta_sources` unconditionally, and compares
  `data` with the existing array-aware `dc_eq` helper. `dc_eq` returning
  `NotImplemented` (different data classes) counts as unequal.
- `Record.get_hash` and the on-disk filename scheme are unchanged: identity is
  still `name` + metadata only, so re-saving the same identity still
  overwrites in place.
- `RecordRegistry.add` becomes an identity upsert:
  - fully equal record → keep existing, warn (current behaviour);
  - same identity (same `get_hash`) but different data → unregister the old
    entry from all indexes and register the new one (last-write-wins in memory,
    matching `save_all_to_yaml`);
  - different identity → register both, as today.
- Document identity vs equality on `Record`, `Record.get_hash` and
  `RecordRegistry.add`.

## Non-goals

- Do not put `data` into `get_hash` / filenames and do not add pruning. That
  was settled in `.scratch/stable-record-hashes/spec.md` (issue #7).
- Do not add a `seed` field to `ProfileMetadata` here. The upsert fixes all
  same-identity re-runs generically; adding seed provenance is a separate
  metadata/identity change and would alter existing filenames.
- No on-disk format change.

## Acceptance

- `record == 0`, `record == "x"`, `record == None`, `0 == record` are `False`;
  `record != 0` is `True`; `record in [0]` is `False`.
- Two records with equal identity but different data are unequal.
- `registry.add(a)` twice keeps one record and warns.
- `registry.add(a)` then `registry.add(b)` where `b` has the same identity and
  different data keeps exactly one record, with `b`'s data, indexed exactly
  once by type and organelle id.
- Records with different metadata still coexist.
- `clear_record` on a non-Record value logs "not found" instead of crashing.
- Existing `tests/test_records.py` save/load/overwrite/legacy tests still pass.
