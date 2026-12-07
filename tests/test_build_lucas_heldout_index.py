"""The held-out LUCAS index follows the pre-registered rules on synthetic tiles.

scripts/build_lucas_heldout_index.py, pre-registered in
docs/experiments/class-separability/retrain_five_forest.md ("LUCAS på tiles
utanför träningen"): points outside every training footprint, class −1
dropped, crops (11–21) only on a same-year tile, other classes on the nearest
year (tie → earlier year, then nearest centre), 512 px tiles, the 2016-frame
flag carried per point, and a stop when the counts differ from the
pre-registered ones. Every tile here is a real .npz in tmp_path.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "scripts")]

import build_lucas_heldout_index as builder  # noqa: E402
from imint.training.nfi_colocate import point_to_pixel  # noqa: E402
from imint.training.tile_config import TileConfig  # noqa: E402
from lucas_tile_coverage import load_truth  # noqa: E402

TILE = TileConfig(size_px=512)
#: Held-out tile centres (10 m lattice); a tile is 5,120 m on a side.
A = (500_000, 6_600_000)      # 2022
B = (502_000, 6_600_000)      # 2022, overlaps A
C = (601_000, 6_600_000)      # 2022, overlaps the training tile T
D = (700_000, 6_600_000)      # two tiles: 2018 and 2021
E = (800_000, 6_600_000)      # two tiles: 2018 and 2022, the 2022 one first by name
T = (600_000, 6_600_000)      # training tile, year 2019


def write_tile(path: Path, centre: tuple[int, int], year: int, *, size: int = 512,
               frame_2016: int | None = None) -> Path:
    arrays = {"easting": np.int64(centre[0]), "northing": np.int64(centre[1]),
              "year": np.int64(year), "spectral": np.zeros((1, size, size), dtype=np.uint8)}
    if frame_2016 is not None:
        arrays["has_frame_2016"] = np.int64(frame_2016)
    np.savez(path, **arrays)
    return path


def truth_row(point_id: str, cls: int, e: float, n: float, year: int = 2022,
              dominant: str | None = None) -> dict:
    return {"point_id": point_id, "source": "eu2022" if year == 2022 else "cop2018",
            "year": year, "lat": 60.0, "lon": 15.0, "easting": float(e), "northing": float(n),
            "lc1": "X", "unified_class": cls,
            "unified_name": "EXCLUDE" if cls == -1 else builder.UNIFIED_CLASSES[cls],
            "forest_dominant": dominant, "is_mixed": cls == 4, "lc1_perc": None, "lu1": "U1"}


@pytest.fixture
def world(tmp_path):
    """Three roots of held-out tiles, one training tile, and the truth."""
    mixed, top2018, top2021 = (tmp_path / name for name in ("mixed", "top2018", "top2021"))
    for root in (mixed, top2018, top2021):
        root.mkdir()
    write_tile(mixed / "a.npz", A, 2022, frame_2016=1)
    write_tile(mixed / "b.npz", B, 2022, frame_2016=0)
    write_tile(mixed / "c.npz", C, 2022)
    # Same centre: only the tile year can break the tie, and by name the
    # 2022 tile would win.
    write_tile(mixed / "e_a2022.npz", E, 2022)
    write_tile(top2018 / "d2018.npz", D, 2018)
    write_tile(top2018 / "e_b2018.npz", E, 2018)
    write_tile(top2021 / "d2021.npz", D, 2021)
    rows = [
        truth_row("near_b", 1, 501_500, 6_600_005, dominant="tall"),   # on A and B, nearer B
        truth_row("near_a", 2, 499_800, 6_600_005, dominant="gran"),   # on A and B, nearer A
        truth_row("excluded", -1, 500_005, 6_600_005),                 # class -1
        truth_row("on_training", 10, 600_500, 6_600_005),              # on C and T (2019)
        truth_row("off_training", 10, 603_000, 6_600_005),             # on C only
        truth_row("crop_same", 11, 499_000, 6_600_005),                # vete 2022 on A (2022)
        truth_row("crop_other", 12, 700_005, 6_600_005),               # korn 2022 on D 2018/2021 only
        truth_row("nearest", 3, 700_005, 6_600_005, dominant="lov"),   # 2022 → D 2021
        # The crop boundary: 10 and 22 are not crops, 21 is; all only on D 2018/2021.
        truth_row("water_other", 10, 700_015, 6_600_005),
        truth_row("majs_other", 21, 700_025, 6_600_005),
        truth_row("hygge_other", 22, 700_035, 6_600_005),
        truth_row("tie", 4, 800_005, 6_600_005, year=2020),            # 2020 → E 2018 (tie with 2022)
        truth_row("nowhere", 1, 900_000, 6_600_000, dominant="tall"),  # on no held-out tile
    ]
    truth_path = tmp_path / "truth.parquet"
    pd.DataFrame(rows).to_parquet(truth_path, index=False)
    training_path = tmp_path / "training.parquet"
    pd.DataFrame({"tile_name": ["t"], "easting": [T[0]], "northing": [T[1]], "year": [2019],
                  "lpis_year": [None]}).to_parquet(training_path, index=False)
    roots = [builder.EvaluationRoot(mixed, "holdout_copy", None, 4),
             builder.EvaluationRoot(top2018, "topup2018", 2018, 2),
             builder.EvaluationRoot(top2021, "topup2021", 2021, 1)]
    return {"truth": truth_path, "training": training_path, "roots": roots, "tmp": tmp_path}


def build(world) -> pd.DataFrame:
    index, _ = builder.build_index(load_truth(world["truth"]), pd.read_parquet(world["training"]),
                                   world["roots"], TILE)
    return index.set_index("point_id")


def test_points_on_any_training_footprint_and_class_minus_1_are_dropped(world):
    index = build(world)
    assert "on_training" not in index.index and "excluded" not in index.index
    assert index.loc["off_training", "tile_name"] == "c"
    assert "nowhere" not in index.index


def test_crops_only_on_a_tile_of_their_survey_year(world):
    index = build(world)
    assert index.loc["crop_same", "tile_name"] == "a"
    assert index.loc["crop_same", "year_delta"] == 0
    assert "crop_other" not in index.index        # korn 2022 has only 2018/2021 tiles
    assert "majs_other" not in index.index        # majs (21) is the last crop class


def test_classes_10_and_22_are_not_crops_and_take_the_nearest_year(world):
    index = build(world)
    for point_id in ("water_other", "hygge_other"):
        assert index.loc[point_id, ["tile_name", "year_delta"]].tolist() == ["d2021", -1]


def test_other_classes_take_the_nearest_year_and_a_tie_takes_the_earlier(world):
    index = build(world)
    assert index.loc["nearest", ["tile_name", "tile_year", "year_delta"]].tolist() == ["d2021", 2021, -1]
    assert index.loc["tie", ["tile_name", "tile_year", "year_delta"]].tolist() == \
        ["e_b2018", 2018, -2]


def test_same_year_tiles_go_to_the_nearest_centre(world):
    index = build(world)
    assert index.loc["near_b", "tile_name"] == "b"
    assert index.loc["near_a", "tile_name"] == "a"


def test_row_col_tile_path_and_columns_follow_the_repo_convention(world):
    index = build(world)
    for point_id, row in index.iterrows():
        centre = {"a": A, "b": B, "c": C, "d2021": D, "e_b2018": E}[row["tile_name"]]
        bbox = TILE.bbox_from_center(*centre)
        assert point_to_pixel(row["Easting"], row["Northing"], bbox, TILE.size_px) == \
            (row["row"], row["col"]), point_id
        assert Path(row["tile_path"]).is_absolute() and Path(row["tile_path"]).stem == row["tile_name"]
    assert set(index["split"]) == {"heldout"}
    # The validator's index columns, as lucas_tile_coverage.py writes them.
    legacy = ["tile_name", "source", "Year", "lat", "lon", "Easting", "Northing", "lc1",
              "unified_class", "unified_name", "forest_dominant", "is_mixed", "lc1_perc", "lu1",
              "row", "col", "split"]
    assert set(legacy) <= set(index.reset_index().columns)


def test_the_2016_frame_flag_is_carried_per_point_as_the_dataset_reads_it(world):
    index = build(world)
    # a: flag 1; b: flag 0; every other tile carries no flag, which the dataset reads as 0.
    assert index["has_frame_2016"].to_dict() == {
        p: p in ("near_a", "crop_same") for p in index.index}


def test_a_tile_that_is_not_512_px_is_refused(world):
    write_tile(world["tmp"] / "mixed" / "c.npz", C, 2022, size=256)
    with pytest.raises(ValueError, match=r"spectral cube \(1, 256, 256\), not 512 px square"):
        build(world)


def test_the_width_is_read_from_the_npy_header_alone(tmp_path):
    path = tmp_path / "t.npz"
    np.savez_compressed(path, spectral=np.zeros((6, 3, 512, 512), dtype=np.float16), year=1)
    assert builder.spectral_shape(path) == (6, 3, 512, 512)
    np.savez(path, image=np.zeros((2, 8, 8), dtype=np.float32))
    assert builder.spectral_shape(path) == (2, 8, 8)


def test_point_id_repeating_across_surveys_is_two_points(world):
    truth = pd.read_parquet(world["truth"])
    again = truth[truth["point_id"] == "near_a"].assign(year=2018, source="cop2018")
    pd.concat([truth, again]).to_parquet(world["truth"], index=False)
    index = build(world).reset_index()
    rows = index[index["point_id"] == "near_a"].sort_values("Year")
    assert rows["Year"].tolist() == [2018, 2022] and rows["tile_name"].tolist() == ["a", "a"]
    assert rows["year_delta"].tolist() == [4, 0]


def expected_counts(per_class: dict[int, int], year_matched: int) -> dict:
    return {"schema": builder.EXPECTED_COUNTS_SCHEMA,
            "per_class": [{"class": c, "name": builder.UNIFIED_CLASSES[c], "points": n}
                          for c, n in per_class.items()],
            "total": sum(per_class.values()), "year_matched_total": year_matched}


#: near_b 1, near_a 2, off_training and water_other 10, crop_same 11,
#: nearest 3, tie 4, hygge_other 22.
PER_CLASS = {1: 1, 2: 1, 3: 1, 4: 1, 10: 2, 11: 1, 22: 1}


def test_counts_equal_to_the_preregistration_pass(world):
    index, _ = builder.build_index(load_truth(world["truth"]), pd.read_parquet(world["training"]),
                                   world["roots"], TILE)
    counts = builder.check_counts(index, builder.load_expected_counts(expected_counts(PER_CLASS, 4)))
    assert counts["matches_preregistered"]
    assert counts["total"] == 8 and counts["year_matched_total"] == 4


@pytest.mark.parametrize("per_class,year_matched,message", [
    ({**PER_CLASS, 10: 3}, 4, "class 10 (vatten): index 2, pre-registered 3"),
    ({**PER_CLASS, 12: 1}, 4, "class 12 (korn): index 0, pre-registered 1"),
    (PER_CLASS, 5, "year-matched: index 4, pre-registered 5"),
])
def test_a_count_mismatch_stops_the_build(world, per_class, year_matched, message):
    index, _ = builder.build_index(load_truth(world["truth"]), pd.read_parquet(world["training"]),
                                   world["roots"], TILE)
    with pytest.raises(ValueError, match="differs from the pre-registered count") as caught:
        builder.check_counts(index, builder.load_expected_counts(expected_counts(per_class, year_matched)))
    assert message in str(caught.value)


def test_expected_counts_must_name_schema_classes_and_sum():
    bad_name = expected_counts(PER_CLASS, 4)
    bad_name["per_class"][0]["name"] = "granskog"
    with pytest.raises(ValueError, match="schema class"):
        builder.load_expected_counts(bad_name)
    bad_total = dict(expected_counts(PER_CLASS, 4), total=7)
    with pytest.raises(ValueError, match="sum"):
        builder.load_expected_counts(bad_total)


def test_the_committed_preregistered_count_is_the_approved_one():
    payload = json.loads((REPO / "config" / "lucas_heldout_expected_counts.json").read_text())
    expected = builder.load_expected_counts(payload)
    names = {builder.UNIFIED_CLASSES[c]: n for c, n in expected["per_class"].items()}
    assert names == {"tallskog": 295, "granskog": 263, "lövskog": 120, "blandskog": 367,
                     "vatten": 653, "våtmark": 188, "buskdominerad mark": 255, "öppen mark": 112,
                     "öppen mark utan vegetation": 91, "bebyggelse": 57, "vete": 4, "korn": 1,
                     "slåttervall": 5, "bete": 54}
    assert expected["total"] == 2465 and expected["year_matched_total"] == 1215


@pytest.mark.parametrize("change,message", [
    (lambda w: (w["tmp"] / "top2021" / "x.npz").write_bytes(
        (w["tmp"] / "top2021" / "d2021.npz").read_bytes()), "the freeze declares 1"),
    (lambda w: write_tile(w["tmp"] / "top2018" / "d2018.npz", D, 2019), "tile year 2019 in the 2018 root"),
])
def test_roots_must_match_the_freeze(world, change, message):
    change(world)
    with pytest.raises(ValueError, match=message):
        build(world)


def test_a_tile_name_in_two_roots_is_refused(world):
    write_tile(world["tmp"] / "top2021" / "a.npz", A, 2021)
    roots = [r if r.role != "topup2021" else builder.EvaluationRoot(r.root, r.role, 2021, 2)
             for r in world["roots"]]
    with pytest.raises(ValueError, match="tile name a in two roots"):
        builder.build_index(load_truth(world["truth"]), pd.read_parquet(world["training"]), roots, TILE)


def test_roots_come_from_the_freeze_manifest():
    manifest = {"evaluation_roots": [
        {"root": "/cephfs/campaign", "tiles": 475, "role": "campaign"},
        {"root": "/cephfs/holdout", "tiles": 1241, "role": "holdout_copy", "year": None},
        {"root": "/cephfs/top2018", "tiles": 133, "role": "topup2018", "year": 2018}]}
    roots = builder.roots_from_freeze(manifest)
    assert [(str(r.root), r.role, r.year, r.tiles) for r in roots] == [
        ("/cephfs/campaign", "campaign", None, 475), ("/cephfs/holdout", "holdout_copy", None, 1241),
        ("/cephfs/top2018", "topup2018", 2018, 133)]
    with pytest.raises(ValueError, match="no evaluation_roots"):
        builder.roots_from_freeze({})


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_cli(world, monkeypatch, counts: dict, *extra: str) -> Path:
    counts_path = world["tmp"] / "counts.json"
    counts_path.write_text(json.dumps(counts))
    out = world["tmp"] / "out" / "index.parquet"
    out.parent.mkdir(exist_ok=True)
    freeze = world["tmp"] / "freeze.json"
    freeze.write_text(json.dumps({"evaluation_roots": [
        {"root": str(r.root), "tiles": r.tiles, "role": r.role, "year": r.year}
        for r in world["roots"]]}))
    argv = ["build_lucas_heldout_index.py",
            "--truth", str(world["truth"]), "--truth-sha256", sha256(world["truth"]),
            "--training-manifest", str(world["training"]),
            "--training-manifest-sha256", sha256(world["training"]),
            "--freeze-manifest", str(freeze), "--freeze-manifest-sha256", sha256(freeze),
            "--expected-counts", str(counts_path), "--out", str(out), *extra]
    monkeypatch.setattr(sys, "argv", argv)
    builder.main()
    return out


def test_cli_writes_the_index_and_a_sidecar_with_input_digests(world, monkeypatch):
    out = run_cli(world, monkeypatch, expected_counts(PER_CLASS, 4))
    meta = json.loads(out.with_name(out.name + ".meta.json").read_text())
    assert meta["index"]["sha256"] == sha256(out) and meta["index"]["rows"] == 8
    assert meta["inputs"]["truth"]["sha256"] == sha256(world["truth"])
    assert meta["inputs"]["training_manifest"]["sha256"] == sha256(world["training"])
    assert set(meta["inputs"]) == {"truth", "training_manifest", "freeze_manifest", "expected_counts"}
    assert meta["rules_version"] == builder.RULES_VERSION and meta["counts"]["matches_preregistered"]
    assert sorted(meta["tiles_by_root"].values()) == [1, 2, 4]
    assert meta["on_training_footprint"] == 1 and meta["excluded_class_minus_1"] == 1
    assert meta["crops_only_on_other_year_tiles"] == 2
    assert meta["has_frame_2016"] == {"tiles": 1, "points": 2}
    assert len(pd.read_parquet(out)) == 8
    # Never overwritten.
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        run_cli(world, monkeypatch, expected_counts(PER_CLASS, 4))


def test_cli_writes_nothing_on_a_count_mismatch(world, monkeypatch):
    with pytest.raises(ValueError, match="differs from the pre-registered count"):
        run_cli(world, monkeypatch, expected_counts({**PER_CLASS, 1: 2}, 4))
    assert not any((world["tmp"] / "out").iterdir())


def test_cli_refuses_an_input_with_another_digest(world, monkeypatch):
    with pytest.raises(ValueError, match="sha256"):
        run_cli(world, monkeypatch, expected_counts(PER_CLASS, 4), "--truth-sha256", "0" * 64)
