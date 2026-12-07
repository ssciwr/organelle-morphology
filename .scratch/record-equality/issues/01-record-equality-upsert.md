# 01 — Record equality contract and registry identity upsert

Type: task
Status: resolved
Blocked by: —

Spec: `../spec.md` (source: GitHub issue #8).

## What

Fix the two defects in `Record.__eq__` and make `RecordRegistry.add` replace a
same-identity record whose data changed instead of silently keeping the stale
one. Filenames/identity stay unchanged (issue #7 design).

## Changes

1. `src/organelle_morphology/records.py`
   - `Record.__eq__`: return `NotImplemented` when `value` is not a `Record`;
     compare `name`, `meta`, `meta_project`, `meta_sources` with plain `==`;
     then compare `data` using `dc_eq` and treat its `NotImplemented` result as
     unequal (do not rely on truthiness). Remove the commented-out block.
   - `RecordRegistry.add`: before appending, look for an existing record with
     the same `get_hash()` identity.
     - If `existing == record`, keep the current warning and return.
     - Otherwise unregister `existing` (reuse `clear_record`) and fall through
       to append the new record. Log at info level that stale data was replaced.
   - Update `Record` docstring and `get_hash` docstring to state the
     identity-vs-equality split, and document the upsert on `add`.
2. Tests in `tests/test_records.py`
   - Non-Record comparisons: `== 0`, `== "x"`, `== None`, `0 == rec`,
     `rec != 0`, `rec in [0]` (or `0 in [rec]`), and `clear_record(0)` logging
     instead of raising.
   - Same identity + different data: records unequal; registry ends with one
     record holding the new data; `get_by_type` / `get_by_organelle` contain it
     exactly once.
   - Identical duplicate add still warns and keeps one record.
   - Different metadata still coexists.
   - Keep all existing tests green (`test_registry_save_load_real_records`,
     `test_registry_clear_record`, stable-hash tests).

Use the existing `MockProp` / `_mcs_data` / `_mcs_meta` helpers where possible;
build a second record with changed `MockProp.mock_int` or changed `McsData`
values for the same identity. No on-disk format change.

## Verify

```
cd /home/kriedmiller/projects/organelle-morphology/worktrees/record-equality
/home/kriedmiller/software/miniforge3/envs/morph/bin/python -m pytest tests/test_records.py -q
```

Then run the broader relevant tests (`tests/test_profile_calculations.py`,
`tests/test_distance_calculations.py`, `tests/test_mcs_analysis.py`) and report
any pre-existing failures separately from regressions.

Commit the ticket, spec and fix on `fix/record-equality` with a clear message.

## Comments

### 2026-12-02 — resolved

Implemented on `fix/record-equality` @ `87781ae`.

- `Record.__eq__`: `isinstance` guard returning `NotImplemented`, strict
  comparison of `name`/`meta`/`meta_project`/`meta_sources`, and array-aware
  `dc_eq` comparison of `data` (`NotImplemented` treated as unequal).
- `RecordRegistry.add`: identity upsert backed by `_records_by_identity`
  (O(1) lookup, no per-add rescan); equal duplicates still warn, while
  same-identity changed data replaces the stale entry in every index.
- `array_safe_eq`: compares list↔tuple sequences element-wise so data
  round-tripped through YAML still compares equal.
- Tests: `tests/test_records.py` 22 passed. Full suite 249 passed with only the
  two pre-existing skeletonization env failures
  (`test_calculate_skeleton_profiles`, `test_statistics_integration`)
  reproducing on the parent commit.
- Benchmark: 400 unique `McsData` adds 51 s → ~0.15–0.25 s, with linear
  scaling (100/200/400/800/1600 → 0.066/0.135/0.264/0.519/1.010 s).
