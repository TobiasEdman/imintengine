"""The QML producer contract module: truth rule, tile choice, tables, features, writers."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_against_nfi import derive_nfi_forest_class

from imint.eval import qml_export as qe
from imint.schema.unified_schema import UNIFIED_CLASSES

ZERO = dict.fromkeys(qe.VOLUME_COLUMNS, 0.0)


def volumes(**values: float) -> dict[str, float]:
    return {**ZERO, **values}


@pytest.mark.parametrize("row, expected", [
    (volumes(VolPine=100.0), qe.Truth(100.0, False, 1)),
    (volumes(VolContorta=60.0, VolSpruce=40.0), qe.Truth(100.0, False, 1)),
    (volumes(VolSpruce=90.0, VolBirch=10.0), qe.Truth(100.0, False, 2)),
    (volumes(VolBirch=80.0, VolPine=20.0), qe.Truth(100.0, False, 3)),
    (volumes(VolPine=50.0, VolOtherDec=50.0), qe.Truth(100.0, False, 4)),
    (volumes(), qe.Truth(0.0, True, 0)),
])
def test_truth_rule_classes_and_verified_treeless(row, expected):
    assert qe.plot_truth(row, derive_nfi_forest_class) == expected


@pytest.mark.parametrize("bad", [math.nan, None, pd.NA, -1.0, math.inf])
def test_invalid_volume_is_invalid_truth_not_a_class(bad):
    assert qe.plot_truth(volumes(VolPine=10.0, VolBirch=bad), derive_nfi_forest_class) is None
    nullable = pd.Series(volumes(VolPine=10.0, VolBirch=bad), dtype="Float64")
    assert qe.plot_truth(nullable, derive_nfi_forest_class) is None


def test_total_volume_is_the_left_to_right_sum_of_the_five_species():
    row = dict(zip(qe.VOLUME_COLUMNS, (0.1, 0.2, 0.3, 0.4, 0.5), strict=True))
    assert qe.plot_truth(row, derive_nfi_forest_class).total_volume == 0.1 + 0.2 + 0.3 + 0.4 + 0.5


def test_class_order_names_the_unified_forest_classes():
    assert dict(qe.UNIFIED_TO_CLASS) == {1: 1, 2: 2, 3: 3, 4: 4}
    assert all(UNIFIED_CLASSES[u] == qe.CLASS_NAMES[c] for u, c in qe.UNIFIED_TO_CLASS.items())
    assert qe.manifest_truth_rule()["class_order"] == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("returned", [None, 28, 0])
def test_classifier_outside_the_forest_classes_fails_loudly(returned):
    with pytest.raises(ValueError, match="forest classifier"):
        qe.plot_truth(volumes(VolPine=5.0), lambda row, *, dominant_frac: returned)


def candidate(name, *failed, frame=False, overlap=False, role="cohort"):
    return qe.Candidate(name, role, frozenset(failed), frame, overlap)


def test_freeze_order_prefers_the_2016_baseline_then_the_name():
    assert qe.choose_tile([candidate("b"), candidate("a")]) == qe.Choice("a", None)
    assert qe.choose_tile([candidate("a"), candidate("z", frame=True)]) == qe.Choice("z", None)


def test_campaign_tile_precedes_the_2016_baseline_and_the_name():
    chosen = qe.choose_tile([candidate("a", frame=True, role="holdout_copy"),
                             candidate("z", role=qe.CAMPAIGN_ROLE)])
    assert chosen == qe.Choice("z", None)


def test_campaign_tiles_fall_back_to_the_2016_baseline_then_the_name():
    tiles = [candidate("b", role="campaign"), candidate("c", frame=True, role="campaign"),
             candidate("a", role="campaign"), candidate("0", frame=True)]
    assert qe.choose_tile(tiles) == qe.Choice("c", None)
    assert qe.choose_tile([candidate("b", role="campaign"), candidate("a", role="campaign")]) == qe.Choice("a", None)


def test_tessera_gap_makes_a_preferred_tile_ineligible_and_falls_back():
    chosen = qe.choose_tile([candidate("a", qe.TESSERA_GAP, frame=True), candidate("b")])
    assert chosen == qe.Choice("b", None)


def test_outside_tile_needs_a_tile_failing_only_the_crop():
    assert qe.choose_tile([candidate("b", qe.CROP), candidate("a", qe.YEAR)]) == qe.Choice("b", "outside-tile")
    for failed in ([qe.CROP, qe.TESSERA_GAP], [qe.YEAR], [qe.AUDIT], [qe.CROP, qe.YEAR]):
        assert qe.choose_tile([candidate("a", *failed)]) == qe.Choice("", "no-eligible-tile")
    assert qe.choose_tile([]) == qe.Choice("", "no-eligible-tile")


def test_holdout_overlap_excludes_the_chosen_tile_without_reselection():
    chosen = qe.choose_tile([candidate("a", overlap=True), candidate("b")])
    assert chosen == qe.Choice("a", "footprint-overlap")


def test_candidate_names_must_be_unique_and_nonempty():
    with pytest.raises(ValueError):
        qe.choose_tile([candidate("a"), candidate("a")])
    with pytest.raises(ValueError):
        qe.choose_tile([candidate("")])


def test_failed_checks_reads_nothing_more_of_an_unaudited_tile():
    assert qe.failed_checks(plot_year=2020, tile_year=None, tessera_year=None, in_crop=False,
                            tessera_at_plot=False) == {qe.AUDIT}
    assert qe.failed_checks(plot_year=2020, tile_year=2021, tessera_year=2020, in_crop=False,
                            tessera_at_plot=True) == {qe.YEAR, qe.CROP}
    assert qe.failed_checks(plot_year=2020, tile_year=2020, tessera_year=2020, in_crop=True,
                            tessera_at_plot=True) == set()


@pytest.mark.parametrize("tessera_year", [2024, None])
def test_a_clamped_or_missing_tessera_year_fails_its_check(tessera_year):
    failed = qe.failed_checks(plot_year=2025, tile_year=2025, tessera_year=tessera_year, in_crop=True,
                              tessera_at_plot=True)
    assert failed == {qe.TESSERA_YEAR}
    # Not a crop failure, so the plot-year has no tile rather than an outside one.
    assert qe.choose_tile([qe.Candidate("a", "cohort", failed, True, False)]) == qe.Choice("", "no-eligible-tile")


def test_centre_crop_matches_run_inference_offsets():
    inside = [qe.in_centre_crop(r, 100, height=512, width=512, size=504) for r in (3, 4, 507, 508)]
    assert inside == [False, True, True, False]
    assert qe.in_centre_crop(0, 0, height=8, width=8, size=504)


def test_footprint_overlap_needs_positive_area():
    holdout = np.array([[0.0, 0.0, 160.0, 160.0]])
    assert qe.overlaps_any((80.0, 0.0, 240.0, 160.0), holdout)
    assert not qe.overlaps_any((160.0, 0.0, 320.0, 160.0), holdout)   # shares an edge only
    assert not qe.overlaps_any((0.0, 160.0, 160.0, 320.0), holdout)
    assert not qe.overlaps_any((0.0, 0.0, 1.0, 1.0), np.empty((0, 4)))


def plot(tract, year=2020):
    return qe.PlotYear(str(tract), "1", year, 500_000.0, 6_500_000.0)


def test_plan_tables_apply_precedence_and_truth_only_after_the_choice():
    a, b, c, d = plot(1), plot(2), plot(3), plot(4)
    choices = {a: qe.Choice("t", None), b: qe.Choice("t", None),
               c: qe.Choice("", "no-eligible-tile"), d: qe.Choice("t", "outside-tile")}
    truths = {a: qe.Truth(0.0, True, 0), b: None}
    tiles = {"t": qe.TileIdentity("t", 2020, "a" * 64)}
    tables = qe.plan_tables(choices, truths, tiles)
    assert tables["exclusions"].to_pylist() == [
        {"TractID": "2", "PlotID": "1", "Year": 2020, "reason": "invalid-truth"},
        {"TractID": "3", "PlotID": "1", "Year": 2020, "reason": "no-eligible-tile"},
        {"TractID": "4", "PlotID": "1", "Year": 2020, "reason": "outside-tile"}]
    assert tables["observations"]["tile_name"].to_pylist() == ["t", "t", "", "t"]
    assert tables["truth"].to_pylist() == [{"TractID": "1", "PlotID": "1", "Year": 2020,
                                            "total_volume": 0.0, "treeless_verified": True,
                                            "class_id": 0}]
    with pytest.raises(ValueError, match="truth is read"):
        qe.plan_tables(choices, {**truths, d: qe.Truth(1.0, False, 1)}, tiles)


@pytest.mark.parametrize("change, message", [
    (lambda ch, tl: tl.update(u=qe.TileIdentity("u", 2020, "a" * 64)), "exactly the chosen"),
    (lambda ch, tl: tl.update(t=qe.TileIdentity("t", 2019, "a" * 64)), "another year"),
    (lambda ch, tl: tl.update(t=qe.TileIdentity("t", 2020, "A" * 64)), "SHA-256"),
    (lambda ch, tl: ch.update({qe.PlotYear("9", "1", 2020, 1.0, 6_500_000.0): qe.Choice("", "no-eligible-tile")}),
     "Easting"),
    (lambda ch, tl: ch.update({plot(9): qe.Choice("", "outside-tile")}), "no chosen tile"),
    (lambda ch, tl: ch.update({plot(9): qe.Choice("t", "invalid-truth")}), "cannot decide"),
])
def test_plan_tables_refuse_what_the_consumer_refuses(change, message):
    choices = {plot(1): qe.Choice("t", "outside-tile")}
    tiles = {"t": qe.TileIdentity("t", 2020, "a" * 64)}
    change(choices, tiles)
    with pytest.raises(ValueError, match=message):
        qe.plan_tables(choices, {}, tiles)


@pytest.mark.parametrize("tract", ["01", "-1", "+1", "1.0", "1e3", " 1", ""])
def test_plan_tables_refuse_noncanonical_ids(tract):
    choices = {qe.PlotYear(tract, "1", 2020, 500_000.0, 6_500_000.0): qe.Choice("", "no-eligible-tile")}
    with pytest.raises(ValueError, match="canonical"):
        qe.plan_tables(choices, {}, {})
    plot_side = {qe.PlotYear("1", tract, 2020, 500_000.0, 6_500_000.0): qe.Choice("", "no-eligible-tile")}
    with pytest.raises(ValueError, match="canonical"):
        qe.plan_tables(plot_side, {}, {})


def test_plan_tables_accept_canonical_ids_including_zero():
    choices = {qe.PlotYear(t, "0", 2020, 500_000.0, 6_500_000.0): qe.Choice("", "no-eligible-tile")
               for t in ("0", "10", "907")}
    assert qe.plan_tables(choices, {}, {})["observations"]["TractID"].to_pylist() == ["0", "10", "907"]


def tiny_tables():
    choices = {plot(1): qe.Choice("t", None), plot(2): qe.Choice("", "no-eligible-tile")}
    return qe.plan_tables(choices, {plot(1): qe.Truth(12.5, False, 3)},
                          {"t": qe.TileIdentity("t", 2020, "b" * 64)})


def test_writer_publishes_exact_types_without_dictionaries(tmp_path):
    for name, table in tiny_tables().items():
        record = qe.write_table(tmp_path, name, table)
        path = tmp_path / record["path"]
        assert record["bytes"] == path.stat().st_size and record["rows"] == table.num_rows
        parquet = pq.ParquetFile(path)
        assert parquet.schema_arrow.equals(qe.TABLE_SCHEMAS[name], check_metadata=False)
        encodings = {e for g in range(parquet.metadata.num_row_groups)
                     for c in range(parquet.metadata.num_columns)
                     for e in parquet.metadata.row_group(g).column(c).encodings}
        assert not any("DICTIONARY" in e for e in encodings)


def test_writer_is_create_only_and_refuses_symlinks(tmp_path):
    table = tiny_tables()["tiles"]
    qe.write_table(tmp_path, "tiles", table)
    with pytest.raises(FileExistsError):
        qe.write_table(tmp_path, "tiles", table)
    other = tmp_path / "other"
    other.mkdir()
    (other / "observations.parquet").symlink_to(tmp_path / "target")
    with pytest.raises(FileExistsError):
        qe.write_table(other, "observations", tiny_tables()["observations"])
    assert not (tmp_path / "target").exists()


def test_writer_refuses_over_the_consumer_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(qe, "MAX_ARTIFACT_BYTES", 64)
    with pytest.raises(ValueError, match="bound"):
        qe.write_table(tmp_path, "observations", tiny_tables()["observations"])
    assert not (tmp_path / "observations.parquet").exists()


def test_writer_refuses_nulls_and_foreign_schemas(tmp_path):
    schema = qe.TABLE_SCHEMAS["tiles"]
    nulls = pa.Table.from_pydict({"tile_name": [None], "Year": [2020], "sha256": ["a" * 64]}, schema=schema)
    with pytest.raises(ValueError, match="null"):
        qe.write_table(tmp_path, "tiles", nulls)
    wide = pa.table({"tile_name": ["t"], "Year": pa.array([2020], pa.int32()), "sha256": ["a" * 64]})
    with pytest.raises(ValueError, match="schema"):
        qe.write_table(tmp_path, "tiles", wide)


def test_decoded_bound_refuses_dictionary_strings():
    table = tiny_tables()["observations"]
    sink = pa.BufferOutputStream()
    pq.write_table(table, sink, use_dictionary=True)
    with pytest.raises(ValueError, match="plain-encoded"):
        qe.decoded_bound(pq.ParquetFile(pa.BufferReader(sink.getvalue())), table.schema)


def test_json_writer_is_create_only_and_refuses_nan(tmp_path):
    qe.write_json(tmp_path / "plan.json", {"a": 1})
    with pytest.raises(FileExistsError):
        qe.write_json(tmp_path / "plan.json", {"a": 1})
    with pytest.raises(ValueError):
        qe.write_json(tmp_path / "nan.json", {"a": math.nan})


def test_every_arm_declares_its_width_and_rung():
    assert set(qe.RUNGS) == set(qe.WIDTHS) == set(qe.ARMS)
    assert all(type(rung) is int and rung >= 1 for rung in qe.RUNGS.values())


def test_centre_crop_is_the_arithmetic_of_in_centre_crop():
    assert qe.centre_crop(height=512, width=520, size=504) == (4, 8, 504)
    assert qe.centre_crop(height=8, width=6, size=504) == (1, 0, 6)


def keys(count):
    return [(str(t), "1", 2020) for t in range(1, count + 1)]


def vectors(count, width, seed=0):
    return np.random.default_rng(seed).uniform(0.5, 1.0, (count, width)).astype(np.float32)


def test_feature_table_has_the_contract_schema_and_writes_every_row_valid():
    table = qe.feature_table(keys(3), ["t", "t", "u"], vectors(3, 4))
    assert table.schema.equals(qe.feature_schema(4))
    assert table.column_names == ["TractID", "PlotID", "Year", "tile_name", "validity",
                                  "f000", "f001", "f002", "f003"]
    assert table["validity"].to_pylist() == [qe.VALID] * 3
    assert np.array_equal(np.column_stack([table[f"f{i:03d}"].to_numpy() for i in range(4)]), vectors(3, 4))


INVALID = {
    "an all-zero row": lambda v: v.__setitem__((1, slice(None)), 0.0),
    "a NaN": lambda v: v.__setitem__((0, 2), np.nan),
    "an infinity": lambda v: v.__setitem__((2, 0), np.inf),
}


@pytest.mark.parametrize("change", INVALID.values(), ids=INVALID)
def test_valid_vectors_and_feature_table_refuse_what_valid_cannot_describe(change):
    values = vectors(3, 4)
    assert qe.valid_vectors(values)
    change(values)
    assert not qe.valid_vectors(values)
    with pytest.raises(ValueError, match="finite float32 vectors"):
        qe.feature_table(keys(3), ["t"] * 3, values)


def test_feature_table_refuses_mismatched_or_widened_input():
    with pytest.raises(ValueError, match="one vector"):
        qe.feature_table(keys(3), ["t"] * 2, vectors(3, 4))
    assert not qe.valid_vectors(vectors(3, 4).astype(np.float64))
    assert not qe.valid_vectors(vectors(3, 4)[0])
    with pytest.raises(ValueError, match="finite float32 vectors"):
        qe.feature_table(keys(3), ["t"] * 3, vectors(3, 4).astype(np.float64))


def test_feature_shards_split_under_a_reduced_bound_contiguous_and_complete(tmp_path, monkeypatch):
    width = qe.WIDTHS["tessera_r2"]
    rows = 400   # enough that the rows, not the 128-column footer, dominate a file
    table = qe.feature_table(keys(rows), ["t"] * rows, vectors(rows, width))
    whole, split = tmp_path / "whole", tmp_path / "split"
    whole.mkdir()
    split.mkdir()
    [single] = qe.write_feature_shards(whole, "tessera_r2", table)
    assert single["path"] == "tessera_r2-000.parquet" and single["rows"] == rows
    bound = single["bytes"] // 3
    monkeypatch.setattr(qe, "MAX_ARTIFACT_BYTES", bound)
    records = qe.write_feature_shards(split, "tessera_r2", table)
    assert len(records) > 3
    assert [r["path"] for r in records] == [f"tessera_r2-{n:03d}.parquet" for n in range(len(records))]
    for record in records:
        path = split / record["path"]
        parquet = pq.ParquetFile(path)
        assert record["bytes"] == path.stat().st_size <= bound
        assert qe.decoded_bound(parquet, qe.feature_schema(width)) <= bound
        assert record["rows"] == parquet.metadata.num_rows
        assert record["sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    shards = [pq.read_table(split / record["path"]) for record in records]
    assert pa.concat_tables(shards).equals(table)


def test_a_row_over_the_bound_is_refused(tmp_path, monkeypatch):
    table = qe.feature_table(keys(2), ["t"] * 2, vectors(2, 8))
    monkeypatch.setattr(qe, "MAX_ARTIFACT_BYTES", 64)
    with pytest.raises(ValueError, match="one row exceeds"):
        qe.encode_shards(table, qe.feature_schema(8), "tessera_r2")


@pytest.mark.parametrize("arm, number", [("prithvi600m", 0), ("tessera_r2", 1000), ("tessera_r2", -1)])
def test_shard_names_stay_in_the_contract(arm, number):
    with pytest.raises(ValueError, match="no shard"):
        qe.shard_name(arm, number)


def test_manifest_is_create_only_and_bounded(tmp_path, monkeypatch):
    qe.write_manifest(tmp_path, {"a": 1})
    with pytest.raises(FileExistsError):
        qe.write_manifest(tmp_path, {"a": 1})
    monkeypatch.setattr(qe, "MAX_MANIFEST_BYTES", 8)
    (tmp_path / "big").mkdir()
    with pytest.raises(ValueError, match="bound"):
        qe.write_manifest(tmp_path / "big", {"packages": "x" * 16})
    assert not (tmp_path / "big" / qe.MANIFEST_FILE).exists()
