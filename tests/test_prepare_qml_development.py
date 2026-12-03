"""The QML development plan on synthetic tiles and a synthetic freeze.

Every tile, plot and volume here is invented; no NFI data is read.
"""
from __future__ import annotations

import inspect
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import extract_plot_features
import prepare_qml_development as prep

from imint.eval import qml_export as qe
from imint.eval.fieldtruth import NFI_KEY, sha256_file
from tests.nfi_freeze_fixtures import complete_manifest

SIDE = 16          # tile pixels
CROP = 12          # both arms' crop: pixels 2..13 survive
WEST, SOUTH = 500_000.0, 6_500_000.0
AUX = {"prithvi600m_r2": ["dem", "height"], "tessera_r2": ["dem"]}
PINE = dict(VolPine=100.0, VolContorta=0.0, VolSpruce=0.0, VolBirch=0.0, VolOtherDec=0.0)


def volumes(**values):
    return {**dict.fromkeys(qe.VOLUME_COLUMNS, 0.0), **values}


def write_tile(path: Path, *, year: int, west: float, frame_2016: bool = False,
               tessera_gap: tuple[int, int] | None = None, tessera_lag: int | None = 0) -> None:
    """``tessera_lag`` is how many years the stamped tessera_year lies before
    the tile year, as the enricher's clamp leaves it; None stamps none."""
    tessera = np.full((128, SIDE, SIDE), 0.2, np.float32)
    if tessera_gap:
        tessera[:, tessera_gap[0], tessera_gap[1]] = 0
    height = np.full((SIDE, SIDE), 12.0, np.float32)
    height[0, 0] = np.nan
    data = dict(
        spectral=np.full((24, SIDE, SIDE), 0.1, np.float32), tessera=tessera, has_tessera=1,
        tessera_source="geotessera-0.10.2", s1_vv_vh=np.ones((2, SIDE, SIDE), np.float32),
        s1_enrich_v=4, s1_source="pc-rtc-gamma0", has_s1=1,
        b08=np.ones((4, SIDE, SIDE), np.float32), rededge=np.ones((12, SIDE, SIDE), np.float32),
        year=year, easting=west + SIDE * 5, northing=SOUTH + SIDE * 5,
        doy=np.array([280, 150, 180, 210]),
        bbox_3006=np.array([west, SOUTH, west + SIDE * 10, SOUTH + SIDE * 10]),
        dem=np.ones((SIDE, SIDE), np.float32), height=height)
    if tessera_lag is not None:
        data["tessera_year"] = np.int32(year - tessera_lag)
    if frame_2016:
        data.update(has_frame_2016=1, frame_2016=np.ones((6, SIDE, SIDE), np.float32),
                    s1_vv_vh_2016=np.ones((2, SIDE, SIDE), np.float32))
    np.savez(path, **data)


# Plot-years: (TractID, PlotID, Year) -> [(tile, row, col), ...] and volumes.
PLOTS = {
    (1, 1, 2020): ([("a_2020", 5, 5)], PINE),                              # included, class 1
    (1, 2, 2020): ([("a_2020", 6, 6), ("b_2020", 5, 5)], volumes()),       # TESSERA gap -> a; treeless
    (2, 1, 2020): ([("c_2021", 5, 5)], PINE),                              # year mismatch
    (2, 2, 2020): ([("a_2020", 0, 5)], PINE),                              # outside the crop
    (3, 1, 2020): ([("d_2020", 5, 5)], PINE),                              # overlaps the holdout tile
    (3, 2, 2020): ([("a_2020", 7, 7)], volumes(VolPine=1.0, VolBirch=np.nan)),  # invalid truth
    (4, 1, 2020): ([("e_2020", 5, 5)], volumes(VolSpruce=50.0)),           # edge-adjacent: included
    (4, 2, 2020): ([("a_2020", 8, 8)], volumes(VolBirch=80.0, VolPine=20.0)),
    (4, 3, 2020): ([("a_2020", 9, 9)], volumes(VolPine=50.0, VolBirch=50.0)),
}
HOLDOUT = (5, 1, 2019)   # on the holdout tile h_2019
TEACHER = (6, 1, 2020)   # in the freeze's training table


def write_index(tmp_path: Path, plot_volumes: dict, name: str = "nfi_index_v5.parquet") -> Path:
    """A v5-shaped index: one row per plot-year and tile, volumes repeated per row."""
    rows = []
    placements = {**{key: tiles for key, (tiles, _) in PLOTS.items()},
                  HOLDOUT: [("h_2019", 5, 5)], TEACHER: [("a_2020", 10, 10)]}
    for (tract, plot, year), tiles in placements.items():
        for tile, row, col in tiles:
            directory = tmp_path / ("holdout_copy" if tile == "h_2019" else "cohort")
            rows.append(dict(tile_name=tile, tile_path=str(directory / f"{tile}.npz"), TractID=tract,
                             PlotID=plot, Year=year, Easting=WEST + 10 * tract + 1, Northing=SOUTH + 10 * plot,
                             **plot_volumes.get((tract, plot, year), PINE), row=row, col=col, tier="GPS"))
    index = tmp_path / name
    pd.DataFrame(rows).to_parquet(index, index=False)
    return index


def build_world(tmp_path: Path, *, contract_source: str = "checkpoint", holdout_root: bool = True) -> list[str]:
    """Write tiles, index, freeze and checkpoint report; return the CLI arguments."""
    cohort, holdout_dir, freeze = tmp_path / "cohort", tmp_path / "holdout_copy", tmp_path / "freeze"
    for directory in (cohort, holdout_dir, freeze):
        directory.mkdir(parents=True)
    write_tile(cohort / "a_2020.npz", year=2020, west=WEST)
    write_tile(cohort / "b_2020.npz", year=2020, west=WEST, frame_2016=True, tessera_gap=(5, 5))
    write_tile(cohort / "c_2021.npz", year=2021, west=WEST + 160)
    write_tile(cohort / "d_2020.npz", year=2020, west=WEST + 1080)   # half over h_2019
    write_tile(cohort / "e_2020.npz", year=2020, west=WEST + 1160)   # touches h_2019's east edge
    write_tile(holdout_dir / "h_2019.npz", year=2019, west=WEST + 1000)
    index = write_index(tmp_path, {key: vol for key, (_, vol) in PLOTS.items()})

    holdout = pd.DataFrame([dict(zip(NFI_KEY, HOLDOUT, strict=True), tile_name="h_2019")])
    holdout.to_parquet(freeze / "holdout.parquet", index=False)
    pd.DataFrame([dict(zip(NFI_KEY, TEACHER, strict=True))]).to_parquet(freeze / "training.parquet", index=False)
    contracts = {arm: {"enabled_aux_names": names, "n_aux_channels": len(names),
                       "count_source": "config", "names_source": contract_source}
                 for arm, names in AUX.items()}
    h_2019 = holdout_dir / "h_2019.npz"
    manifest = complete_manifest(dict(
        schema="nfi-fieldtruth-freeze-v1", campaign={"training_tiles": 0},
        holdout=dict(file="holdout.parquet", sha256=sha256_file(freeze / "holdout.parquet"), observations=1),
        training=dict(file="training.parquet", sha256=sha256_file(freeze / "training.parquet"), observations=1),
        cells={arm: {"img_size": CROP, "input_contract": contract} for arm, contract in contracts.items()},
        tiles={"h_2019": dict(path=str(h_2019), bytes=h_2019.stat().st_size, sha256=sha256_file(h_2019),
                              geometry={"height": SIDE, "width": SIDE, "year": 2019})}))
    (freeze / "manifest.json").write_text(json.dumps(manifest))
    report = tmp_path / "r2_inputs.json"
    report.write_text(json.dumps({"cells": contracts, "computed_channels": ["delta_vh", "delta_vv"],
                                  "nan_nodata_channels": ["height", "markfukt"]}))
    roots = ["--root", f"cohort:{cohort}"] + (["--root", f"holdout_copy:{holdout_dir}"] if holdout_root else [])
    return ["--plot-index", str(index), "--plot-index-sha256", sha256_file(index), *roots,
            "--freeze-dir", str(freeze), "--freeze-manifest-sha256", sha256_file(freeze / "manifest.json"),
            "--checkpoint-inputs", str(report), "--checkpoint-inputs-sha256", sha256_file(report),
            "--audit-cache", str(tmp_path / "audit_cache")]


def rewrite_tile(path: Path, **changes) -> None:
    """Rewrite a synthetic tile in place; a None value removes the array."""
    with np.load(path) as data:
        arrays = dict(data)
    for name, value in changes.items():
        if value is None:
            del arrays[name]
        else:
            arrays[name] = value
    np.savez(path, **arrays)


def run(tmp_path: Path, out: str = "plan", **world) -> Path:
    prep.main(build_world(tmp_path, **world) + ["--out-dir", str(tmp_path / out)])
    return tmp_path / out


def table(out: Path, name: str) -> pd.DataFrame:
    return pq.read_table(out / f"{name}.parquet").to_pandas()


def keyed(frame: pd.DataFrame, column: str) -> dict:
    return {(int(t), int(p), int(y)): v
            for t, p, y, v in zip(frame.TractID, frame.PlotID, frame.Year, frame[column], strict=True)}


def test_plan_ledgers_follow_the_selection_rule(tmp_path):
    out = run(tmp_path)
    observations = table(out, "observations")
    assert keyed(observations, "tile_name") == {
        (1, 1, 2020): "a_2020", (1, 2, 2020): "a_2020", (2, 1, 2020): "", (2, 2, 2020): "a_2020",
        (3, 1, 2020): "d_2020", (3, 2, 2020): "a_2020", (4, 1, 2020): "e_2020",
        (4, 2, 2020): "a_2020", (4, 3, 2020): "a_2020"}
    assert keyed(observations, "Easting")[(4, 1, 2020)] == WEST + 41
    assert keyed(table(out, "exclusions"), "reason") == {
        (2, 1, 2020): "no-eligible-tile", (2, 2, 2020): "outside-tile",
        (3, 1, 2020): "footprint-overlap", (3, 2, 2020): "invalid-truth"}
    truth = table(out, "truth")
    assert keyed(truth, "class_id") == {(1, 1, 2020): 1, (1, 2, 2020): 0, (4, 1, 2020): 2,
                                        (4, 2, 2020): 3, (4, 3, 2020): 4}
    assert keyed(truth, "treeless_verified") == {k: k == (1, 2, 2020) for k in keyed(truth, "class_id")}
    assert keyed(truth, "total_volume")[(1, 2, 2020)] == 0.0
    tiles = table(out, "tiles")
    assert tiles.to_dict("list") == {
        "tile_name": ["a_2020", "d_2020", "e_2020"], "Year": [2020] * 3,
        "sha256": [sha256_file(tmp_path / "cohort" / f"{n}.npz") for n in ("a_2020", "d_2020", "e_2020")]}


def test_a_clamped_or_missing_tessera_year_makes_a_tile_ineligible(tmp_path):
    args = build_world(tmp_path)
    cohort = tmp_path / "cohort"
    write_tile(cohort / "f_2025.npz", year=2025, west=WEST, tessera_lag=1)      # clamped 2025 -> 2024
    write_tile(cohort / "g_2025.npz", year=2025, west=WEST, tessera_lag=None)   # no stamp
    write_tile(cohort / "k_2025.npz", year=2025, west=WEST)
    index = Path(args[args.index("--plot-index") + 1])
    frame = pd.read_parquet(index)
    template = frame[(frame.TractID == 1) & (frame.PlotID == 1)]
    added = [template.assign(TractID=8, PlotID=plot, Year=2025, tile_name=tile,
                             tile_path=str(cohort / f"{tile}.npz"))
             for plot, tiles in ((1, ("f_2025", "g_2025")), (2, ("f_2025", "k_2025"))) for tile in tiles]
    pd.concat([frame, *added]).to_parquet(index, index=False)
    args[args.index("--plot-index-sha256") + 1] = sha256_file(index)
    prep.main(args + ["--out-dir", str(tmp_path / "plan")])
    chosen = keyed(table(tmp_path / "plan", "observations"), "tile_name")
    reasons = keyed(table(tmp_path / "plan", "exclusions"), "reason")
    assert chosen[(8, 1, 2025)] == "" and reasons[(8, 1, 2025)] == "no-eligible-tile"
    assert chosen[(8, 2, 2025)] == "k_2025" and (8, 2, 2025) not in reasons


@pytest.mark.parametrize("stamp", [np.float32(2025.0), np.array([2025, 2025]), np.str_("2025")])
def test_a_malformed_tessera_year_is_refused(tmp_path, stamp):
    tile = tmp_path / "t.npz"
    write_tile(tile, year=2025, west=WEST)
    rewrite_tile(tile, tessera_year=stamp)
    with np.load(tile) as data, pytest.raises(ValueError, match="malformed tessera_year"):
        prep.tessera_year_of(data, tile)


def test_holdout_and_teacher_plot_years_are_never_planned(tmp_path):
    out = run(tmp_path)
    for name in qe.TABLE_SCHEMAS:
        frame = table(out, name)
        if "TractID" in frame:
            keys = set(keyed(frame, "Year"))
            assert HOLDOUT not in keys and TEACHER not in keys
    plan = json.loads((out / qe.PLAN_FILE).read_text())
    assert plan["counts"]["holdout_plot_years_not_planned"] == 1
    assert plan["counts"]["teacher_plot_years_not_planned"] == 1
    assert plan["counts"]["planned"] == len(PLOTS)


def test_a_campaign_root_tile_wins_over_an_earlier_named_cohort_tile(tmp_path):
    args = build_world(tmp_path)
    (tmp_path / "campaign").mkdir()
    write_tile(tmp_path / "campaign" / "z_2020.npz", year=2020, west=WEST)
    index = Path(args[args.index("--plot-index") + 1])
    frame = pd.read_parquet(index)
    first = frame[(frame.TractID == 1) & (frame.PlotID == 1)].assign(
        tile_name="z_2020", tile_path=str(tmp_path / "campaign" / "z_2020.npz"))
    pd.concat([frame, first]).to_parquet(index, index=False)
    args[args.index("--plot-index-sha256") + 1] = sha256_file(index)
    prep.main(args + ["--root", f"campaign:{tmp_path / 'campaign'}", "--out-dir", str(tmp_path / "plan")])
    chosen = keyed(table(tmp_path / "plan", "observations"), "tile_name")
    assert chosen[(1, 1, 2020)] == "z_2020" and chosen[(1, 2, 2020)] == "a_2020"


def test_float_typed_index_ids_are_written_as_canonical_decimal_strings(tmp_path):
    args = build_world(tmp_path)
    index = Path(args[args.index("--plot-index") + 1])
    frame = pd.read_parquet(index)
    frame[["TractID", "PlotID"]] = frame[["TractID", "PlotID"]].astype("float64")
    frame.to_parquet(index, index=False)
    args[args.index("--plot-index-sha256") + 1] = sha256_file(index)
    prep.main(args + ["--out-dir", str(tmp_path / "plan")])
    for name in ("observations", "exclusions", "truth"):
        ids = table(tmp_path / "plan", name)[["TractID", "PlotID"]].to_numpy().ravel().tolist()
        assert ids and all(qe.CANONICAL_ID.fullmatch(i) for i in ids)
    assert sorted(set(table(tmp_path / "plan", "observations").TractID)) == ["1", "2", "3", "4"]


def test_files_have_exact_arrow_types_and_no_dictionary_pages(tmp_path):
    out = run(tmp_path)
    plan = json.loads((out / qe.PLAN_FILE).read_text())
    for name, schema in qe.TABLE_SCHEMAS.items():
        path = out / qe.FILE_NAMES[name]
        parquet = pq.ParquetFile(path)
        assert parquet.schema_arrow.equals(schema, check_metadata=False)
        assert pq.read_table(path).to_pandas().notna().all().all()
        for g in range(parquet.metadata.num_row_groups):
            for c in range(parquet.metadata.num_columns):
                column = parquet.metadata.row_group(g).column(c)
                assert not column.has_dictionary_page
                assert not any("DICTIONARY" in e for e in column.encodings)
        assert plan["artifacts"][name] == {"path": path.name, "bytes": path.stat().st_size,
                                           "sha256": sha256_file(path), "rows": parquet.metadata.num_rows}


def leaves(value):
    """Every key and scalar of a JSON document."""
    if isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from leaves(item)
    else:
        yield value


def test_plan_record_names_rules_and_digests_but_no_plot_tile_or_coordinate(tmp_path):
    args = build_world(tmp_path)
    plan = prep.main(args + ["--out-dir", str(tmp_path / "plan")])
    assert json.loads((tmp_path / "plan" / qe.PLAN_FILE).read_text()) == plan
    assert plan["purpose"] == "development" and plan["inventory_partition"] == "qml-development"
    assert plan["holdout"] == {"freeze_manifest_sha256": args[args.index("--freeze-manifest-sha256") + 1],
                               "approved_by": None}
    assert plan["truth_source"] == {"name": "nfi_index_v5.parquet",
                                    "sha256": args[args.index("--plot-index-sha256") + 1]}
    assert plan["truth_rule"] == qe.manifest_truth_rule()
    assert plan["truth_rule"]["name"] == "nfi-species-volume-dominance" and plan["truth_rule"]["version"] == "1"
    assert plan["selection"] == {"rule": qe.SELECTION_RULE, "chosen_before_inference": True}
    assert plan["counts"]["excluded_by_reason"] == {
        "no-eligible-tile": 1, "outside-tile": 1, "footprint-overlap": 1, "invalid-truth": 1}
    assert plan["arms"]["tessera_r2"] == {"crop": {"size_px": CROP, "placement": "centre"},
                                          "auxiliary_channels": ["dem"]}
    # h_2019 carries only the holdout plot-year, so no planned plot-year audits it.
    assert plan["counts"]["tiles_audited"] == {"passed": 5}
    tiles = {"a_2020", "b_2020", "c_2021", "d_2020", "e_2020", "h_2019"}
    coordinates = {WEST + 10 * t + 1 for t, _, _ in [*PLOTS, HOLDOUT, TEACHER]} | {
        SOUTH + 10 * p for _, p, _ in [*PLOTS, HOLDOUT, TEACHER]}
    for leaf in leaves(plan):
        assert leaf not in {"TractID", "PlotID", "Easting", "Northing"}
        assert not (isinstance(leaf, str) and any(name in leaf for name in tiles))
        assert not (isinstance(leaf, float) and leaf in coordinates)


def test_choice_is_deterministic_and_blind_to_truth(tmp_path):
    args = build_world(tmp_path)
    prep.main(args + ["--out-dir", str(tmp_path / "one")])
    prep.main(args + ["--out-dir", str(tmp_path / "two")])
    shuffled_volumes = dict(zip(PLOTS, reversed([vol for _, vol in PLOTS.values()]), strict=True))
    index = write_index(tmp_path, shuffled_volumes, name="shuffled.parquet")
    args[args.index("--plot-index") + 1] = str(index)
    args[args.index("--plot-index-sha256") + 1] = sha256_file(index)
    prep.main(args + ["--out-dir", str(tmp_path / "three")])
    first, again, shuffled = tmp_path / "one", tmp_path / "two", tmp_path / "three"
    for name in [*qe.FILE_NAMES.values(), qe.PLAN_FILE]:
        assert (first / name).read_bytes() == (again / name).read_bytes()
    for name in ("tiles.parquet", "observations.parquet"):
        assert (first / name).read_bytes() == (shuffled / name).read_bytes()
    assert keyed(table(shuffled, "exclusions"), "reason") != keyed(table(first, "exclusions"), "reason")


def test_output_is_create_only_and_the_plan_record_comes_last(tmp_path, monkeypatch):
    args = build_world(tmp_path)
    out = tmp_path / "plan"
    out.mkdir()
    with pytest.raises(SystemExit, match="refusing"):
        prep.main(args + ["--out-dir", str(out)])
    assert list(out.iterdir()) == []

    def fail_on_truth(directory, name, table):
        if name == "truth":
            raise OSError("disk full")
        return qe.write_table(directory, name, table)
    monkeypatch.setattr(prep, "write_table", fail_on_truth)
    with pytest.raises(OSError):
        prep.main(args + ["--out-dir", str(tmp_path / "partial")])
    assert not (tmp_path / "partial" / qe.PLAN_FILE).exists()


def test_auxiliary_names_must_come_from_the_checkpoint(tmp_path):
    with pytest.raises(ValueError, match="checkpoint configuration"):
        run(tmp_path, contract_source="canonical_default")


def test_checkpoint_report_must_equal_the_frozen_contract(tmp_path):
    args = build_world(tmp_path)
    report = Path(args[args.index("--checkpoint-inputs") + 1])
    changed = json.loads(report.read_text())
    changed["cells"]["tessera_r2"]["enabled_aux_names"] = ["dem", "height"]
    report.write_text(json.dumps(changed))
    args[args.index("--checkpoint-inputs-sha256") + 1] = sha256_file(report)
    with pytest.raises(ValueError, match="differs from the frozen cell"):
        prep.main(args + ["--out-dir", str(tmp_path / "plan")])


def test_holdout_tiles_must_be_in_the_declared_roots(tmp_path):
    with pytest.raises(ValueError, match="absent from the declared roots"):
        run(tmp_path, holdout_root=False)


def test_a_holdout_tile_differing_from_its_frozen_bytes_is_refused(tmp_path):
    args = build_world(tmp_path)
    holdout_tile = tmp_path / "holdout_copy" / "h_2019.npz"
    rewrite_tile(holdout_tile, bbox_3006=np.array([WEST, SOUTH + 5000, WEST + 160, SOUTH + 5160]))
    with pytest.raises(ValueError, match="differs from the frozen tile"):
        prep.main(args + ["--out-dir", str(tmp_path / "plan")])


def test_an_auxiliary_audit_failure_leaves_no_eligible_tile(tmp_path):
    args = build_world(tmp_path)
    rewrite_tile(tmp_path / "cohort" / "e_2020.npz", dem=None)
    plan = prep.main(args + ["--out-dir", str(tmp_path / "plan")])
    assert keyed(table(tmp_path / "plan", "exclusions"), "reason")[(4, 1, 2020)] == "no-eligible-tile"
    assert keyed(table(tmp_path / "plan", "observations"), "tile_name")[(4, 1, 2020)] == ""
    assert plan["counts"]["tiles_audited"] == {"passed": 4, "auxiliary:dem:missing": 1}


def test_input_guard_refuses_a_changed_tile(tmp_path):
    tile = tmp_path / "tile.npz"
    write_tile(tile, year=2020, west=WEST)
    guard = prep.InputGuard()
    guard.capture(tile)
    rewrite_tile(tile, year=2021)
    with pytest.raises(ValueError, match="changed during planning"):
        guard.recheck()


def test_index_rows_disagreeing_on_coordinates_are_refused(tmp_path):
    args = build_world(tmp_path)
    index = Path(args[args.index("--plot-index") + 1])
    frame = pd.read_parquet(index)
    frame.loc[frame.tile_name.eq("b_2020"), "Easting"] += 10.0
    frame.to_parquet(index, index=False)
    args[args.index("--plot-index-sha256") + 1] = sha256_file(index)
    with pytest.raises(ValueError, match="disagree on its coordinates"):
        prep.main(args + ["--out-dir", str(tmp_path / "plan")])


def test_audit_cache_is_reused_and_a_changed_tile_is_audited_again(tmp_path, monkeypatch):
    args = build_world(tmp_path)
    prep.main(args + ["--out-dir", str(tmp_path / "one")])
    cache = tmp_path / "audit_cache"
    assert [len(f.read_text().splitlines()) for f in cache.glob("*.jsonl")] == [5]
    (cache / "crashed.jsonl").write_text('{"schema": "imint.qml-tile-')   # unterminated: ignored
    audited = count_audits(monkeypatch)
    prep.main(args + ["--out-dir", str(tmp_path / "two")])
    assert audited == []
    for name in qe.FILE_NAMES.values():
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    rewrite_tile(tmp_path / "cohort" / "e_2020.npz", dem=np.full((SIDE, SIDE), 2.0, np.float32))
    prep.main(args + ["--out-dir", str(tmp_path / "three")])
    assert audited == ["e_2020"]
    assert len(list(cache.glob("audit-*.jsonl"))) == 2


def count_audits(monkeypatch) -> list[str]:
    """Names of the tiles tile_readiness reads from here on."""
    audited: list[str] = []
    readiness = prep.tile_readiness
    monkeypatch.setattr(prep, "tile_readiness", lambda path: audited.append(path.stem) or readiness(path))
    return audited


def test_a_crop_change_is_evaluated_afresh_over_a_reused_audit(tmp_path, monkeypatch):
    args = build_world(tmp_path)
    prep.main(args + ["--out-dir", str(tmp_path / "one")])
    manifest_path = tmp_path / "freeze" / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for arm in AUX:
        manifest["cells"][arm]["img_size"] = 4          # pixels 6..9 survive now
    manifest_path.write_text(json.dumps(manifest))
    args[args.index("--freeze-manifest-sha256") + 1] = sha256_file(manifest_path)
    audited = count_audits(monkeypatch)
    prep.main(args + ["--out-dir", str(tmp_path / "two")])
    assert audited == []
    before = keyed(table(tmp_path / "one", "exclusions"), "reason")
    after = keyed(table(tmp_path / "two", "exclusions"), "reason")
    assert (1, 1, 2020) not in before and after[(1, 1, 2020)] == "outside-tile"   # pixel (5, 5)
    assert (4, 2, 2020) not in after                                              # pixel (8, 8)


def test_a_new_checkpoint_report_digest_audits_every_tile_again(tmp_path, monkeypatch):
    args = build_world(tmp_path)
    prep.main(args + ["--out-dir", str(tmp_path / "one")])
    report = Path(args[args.index("--checkpoint-inputs") + 1])
    report.write_text(json.dumps(json.loads(report.read_text()), indent=2))   # same contract, new bytes
    args[args.index("--checkpoint-inputs-sha256") + 1] = sha256_file(report)
    audited = count_audits(monkeypatch)
    prep.main(args + ["--out-dir", str(tmp_path / "two")])
    assert sorted(audited) == ["a_2020", "b_2020", "c_2021", "d_2020", "e_2020"]


def test_a_new_plot_pixel_on_a_cached_tile_audits_that_tile_again(tmp_path, monkeypatch):
    args = build_world(tmp_path)
    prep.main(args + ["--out-dir", str(tmp_path / "one")])
    index = Path(args[args.index("--plot-index") + 1])
    frame = pd.read_parquet(index)
    extra = frame[(frame.TractID == 1) & (frame.PlotID == 1)].assign(TractID=7, row=11, col=11)
    pd.concat([frame, extra]).to_parquet(index, index=False)
    args[args.index("--plot-index-sha256") + 1] = sha256_file(index)
    audited = count_audits(monkeypatch)
    prep.main(args + ["--out-dir", str(tmp_path / "two")])
    assert audited == ["a_2020"]
    assert keyed(table(tmp_path / "two", "observations"), "tile_name")[(7, 1, 2020)] == "a_2020"


def test_a_tile_failing_readiness_with_an_error_stops_the_plan(tmp_path):
    args = build_world(tmp_path)
    broken = tmp_path / "cohort" / "e_2020.npz"
    with np.load(broken) as data:
        arrays = dict(data)
    np.savez(broken, **{**arrays, "tessera": np.zeros_like(arrays["tessera"])})
    with pytest.raises(ValueError, match="positive has_tessera"):
        prep.main(args + ["--out-dir", str(tmp_path / "plan")])


def test_feature_extraction_still_refuses_every_partition_but_distill(tmp_path, monkeypatch):
    for partition in ("qml-development", "qml-test-release", "holdout", ""):
        with pytest.raises(ValueError, match="only distill inventory"):
            extract_plot_features.load_tile_inventory(tmp_path / "split.json", partition=partition,
                                                      index_df=pd.DataFrame())
    monkeypatch.setattr(sys, "argv", ["extract_plot_features.py", "--checkpoint", "c.pt",
                                      "--plot-index", "i.parquet", "--out", "o.parquet",
                                      "--tile-inventory-partition", "qml-development"])
    with pytest.raises(SystemExit) as stopped:
        extract_plot_features.main()
    assert stopped.value.code == 2


def contract_constants(tables, reasons, extent, canonical_id, max_parquet, max_decoded,
                       widths, features, validity, max_json) -> dict:
    """The constants both sides must share, in a JSON-comparable form.
    ``features`` maps a width to the feature schema of that width."""
    def columns(schema):
        return [[f.name, str(f.type), f.nullable] for f in schema]
    return {"tables": {name: columns(schema) for name, schema in tables.items()},
            "reasons": dict(reasons), "extent": {axis: list(box) for axis, box in extent.items()},
            "canonical_id": canonical_id, "max_parquet_bytes": max_parquet,
            "max_decoded_table_bytes": max_decoded, "widths": dict(sorted(widths.items())),
            "features": {width: columns(features(width)) for width in sorted(set(widths.values()))},
            "validity": validity, "max_json_bytes": max_json}


PRODUCER_CONSTANTS = contract_constants(qe.TABLE_SCHEMAS, qe.REASONS, qe.EXTENT, qe.CANONICAL_ID.pattern,
                                        qe.MAX_ARTIFACT_BYTES, qe.MAX_ARTIFACT_BYTES, qe.WIDTHS,
                                        qe.feature_schema, qe.VALID, qe.MAX_MANIFEST_BYTES)
CONSUMER_CHECK = r"""
import json, sys
from pathlib import Path
import qml_eo
from qml_eo import artifacts, bundles, imports
from qml_eo.imports import check_export
assert Path(qml_eo.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve()), qml_eo.__file__
""" + inspect.getsource(contract_constants) + r"""
consumer = contract_constants(imports.TABLES, imports.REASONS, imports.EXTENT, imports.CANONICAL_ID.pattern,
                              artifacts.MAX_PARQUET_BYTES, bundles.MAX_DECODED_TABLE_BYTES,
                              bundles.REPRESENTATIONS, imports._features, imports.VALIDITY[0],
                              artifacts.MAX_JSON_BYTES)
assert json.loads(json.dumps(consumer)) == json.loads(sys.argv[5]), consumer
record = check_export(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4])
print(json.dumps({"counts": record["counts"], "holdout_check": record["holdout_check"]}))
"""


def synthetic_release(plan_dir: Path, release: Path) -> None:
    """The plan's four tables plus invented features and manifest blocks, enough
    for the consumer's whole check; the feature side belongs to the next step."""
    plan = json.loads((plan_dir / qe.PLAN_FILE).read_text())
    release.mkdir()
    for name in qe.FILE_NAMES.values():
        (release / name).write_bytes((plan_dir / name).read_bytes())
    observations = pq.read_table(plan_dir / "observations.parquet").to_pandas()
    excluded = set(map(tuple, table(plan_dir, "exclusions")[NFI_KEY].astype(str).to_numpy()))
    included = observations[[tuple(map(str, k)) not in excluded
                             for k in observations[NFI_KEY].to_numpy()]]
    representations = {}
    for arm, width in (("tessera_r2", 128), ("prithvi600m_r2", 256)):
        rng = np.random.default_rng(width)
        columns = {**{k: pa.array(included[k].tolist(), t) for k, t in qe.KEY},
                   "tile_name": pa.array(included.tile_name.tolist(), pa.string()),
                   "validity": pa.array(["valid"] * len(included), pa.string()),
                   **{f"f{i:03d}": pa.array(rng.uniform(0.5, 1.0, len(included)), pa.float32())
                      for i in range(width)}}
        shard = f"{arm}-000.parquet"
        pq.write_table(pa.table(columns), release / shard, use_dictionary=False)
        data = (release / shard).read_bytes()
        representations[arm] = {
            "features": [{"path": shard, "bytes": len(data), "sha256": sha256_file(release / shard),
                          "rows": len(included)}],
            "width": width, "kind": "classifier-input-hook", "backbone": "synthetic", "rung": 2,
            "modalities": ["synthetic"], "time_inputs": [],
            "checkpoint": {"name": "synthetic.pt", "bytes": 1, "sha256": "0" * 64},
            "source_product": {"name": "synthetic", "version": "0"},
            "crop": {**plan["arms"][arm]["crop"], "interpolation": "bilinear", "align_corners": True},
            "auxiliary_channels": plan["arms"][arm]["auxiliary_channels"],
            "auxiliary_source": "checkpoint-config",
            "compatibility": {"inputs_report_sha256": plan["checkpoint_inputs_sha256"]}}
    manifest = {key: plan[key] for key in ("purpose", "inventory_partition", "holdout", "selection",
                                           "coordinates", "truth_source", "truth_rule", "artifacts")}
    manifest.update(schema=qe.CONSUMER["schema"], representations=representations,
                    producer={"repository": "synthetic", "revision": "0" * 40, "image": "synthetic",
                              "packages": {"synthetic": "0"}})
    (release / "manifest.json").write_text(json.dumps(manifest))


def pinned_consumer_check(tmp_path: Path, release: Path, args: list[str]) -> dict:
    """qml-eo's own check of ``release`` at the pinned revision, including the
    frozen-holdout check against the freeze ``args`` names; the import record's
    counts and holdout check. Skips without a qml-eo checkout."""
    repo = os.environ.get("QML_EO_REPO")
    if not repo:
        pytest.skip("set QML_EO_REPO to a qml-eo-experiment checkout to run the pinned consumer's check")
    python = os.environ.get("QML_EO_PYTHON", str(Path(repo) / ".venv" / "bin" / "python"))
    archive = subprocess.run(["git", "-C", repo, "archive", "--format=tar", qe.CONSUMER["revision"],
                              "src/qml_eo"], capture_output=True)
    if archive.returncode or not Path(python).exists():
        pytest.skip(f"qml-eo at {qe.CONSUMER['revision']} or its interpreter is unavailable")
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as tar:
        tar.extractall(tmp_path / "consumer", filter="data")
    freeze_dir = Path(args[args.index("--freeze-dir") + 1])
    freeze = [str(freeze_dir / "manifest.json"), args[args.index("--freeze-manifest-sha256") + 1]]
    checked = subprocess.run(
        [python, "-c", CONSUMER_CHECK, str(tmp_path / "consumer" / "src"), str(release), *freeze,
         json.dumps(PRODUCER_CONSTANTS)],
        capture_output=True, text=True, env={"PATH": os.environ["PATH"], "PYTHONDONTWRITEBYTECODE": "1",
                                              "PYTHONPATH": str(tmp_path / "consumer" / "src")})
    assert checked.returncode == 0, checked.stderr
    return json.loads(checked.stdout)


def test_plan_tables_pass_the_pinned_consumer(tmp_path):
    args = build_world(tmp_path)
    plan_dir = tmp_path / "plan"
    prep.main(args + ["--out-dir", str(plan_dir)])
    synthetic_release(plan_dir, tmp_path / "release")
    record = pinned_consumer_check(tmp_path, tmp_path / "release", args)
    assert record["holdout_check"]["result"] == "plans no frozen holdout plot-year"
    assert record["holdout_check"]["frozen_plot_years"] == 1
    counts = record["counts"]
    plan = json.loads((plan_dir / qe.PLAN_FILE).read_text())
    assert counts["planned"] == plan["counts"]["planned"]
    assert counts["included"] == plan["counts"]["included"]
    assert counts["excluded_by_reason"] == {r: n for r, n in plan["counts"]["excluded_by_reason"].items() if n}
    assert counts["excluded_by_stage"] == {"planned": 4}
