"""The held-out LUCAS scorer: blocks, paired draws, X − Y, undefined draws.

scripts/score_lucas_heldout.py, pre-registered in
docs/experiments/class-separability/retrain_five_forest.md ("LUCAS på tiles
utanför träningen"). Synthetic per-point files stand in for the validator's
dumps; no model runs.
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

import score_lucas_heldout as scorer  # noqa: E402

FRACTIONS = {1: (0.7, 0.2, 0.05, 0.05), 2: (0.2, 0.7, 0.05, 0.05), 3: (0.1, 0.1, 0.4, 0.4)}
DOMINANT = {1: "tall", 2: "gran", 3: "lov"}
CLASSES = (1, 2, 3, 4, 10)


def make_index(n_blocks: int = 8, per_block: int = 30, seed: int = 0) -> pd.DataFrame:
    """Points spread over ``n_blocks`` 50 km squares, every class in every block,
    every point inside the 504 px crop; even blocks' tiles carry the 2016 frame."""
    rng = np.random.default_rng(seed)
    rows = []
    for block in range(n_blocks):
        for i in range(per_block):
            cls = CLASSES[i % len(CLASSES)]
            rows.append({
                "tile_name": f"tile{block}", "point_id": f"{block}-{i}", "Year": 2022,
                "Easting": 400_000 + block * 50_000 + rng.uniform(0, 49_000),
                "Northing": 6_500_000 + rng.uniform(0, 49_000),
                "unified_class": cls, "unified_name": scorer.UNIFIED_CLASSES[cls],
                "forest_dominant": DOMINANT.get(cls), "is_mixed": cls == 4,
                "row": 50 + i, "col": 60 + i, "split": "heldout",
                "tile_year": 2022 - (i % 3 == 0), "has_frame_2016": block % 2 == 0,
            })
    index = pd.DataFrame(rows)
    index["year_delta"] = index["tile_year"] - index["Year"]
    return index


def per_point(index: pd.DataFrame, pred: np.ndarray, argmax: np.ndarray | None = None) -> pd.DataFrame:
    """A validator dump (--fraction --fold-28) with the given folded predictions."""
    argmax = pred.clip(1, 3) if argmax is None else argmax
    fractions = np.array([FRACTIONS[int(a)] for a in argmax])
    frame = index[["point_id", "Year", "tile_name", "unified_class", "unified_name", "split",
                   "forest_dominant", "is_mixed", "Easting", "Northing", "tile_year", "year_delta",
                   "has_frame_2016"]].copy()
    frame["pred_class"] = pred
    frame["pred_class_raw"] = pred
    for column, values in zip(("frac_tall", "frac_gran", "frac_trivial", "frac_adel"), fractions.T):
        frame[column] = values
    frame["frac_argmax"] = argmax
    return frame


def cells_from(index: pd.DataFrame, preds: dict[str, np.ndarray]) -> dict[str, pd.DataFrame]:
    truth = index["unified_class"].to_numpy()
    return {cell: per_point(index, preds.get(cell, truth)) for cell in scorer.CELLS}


def noisy(index: pd.DataFrame, error_rate: float, seed: int) -> np.ndarray:
    truth = index["unified_class"].to_numpy()
    rng = np.random.default_rng(seed)
    wrong = rng.random(len(truth)) < error_rate
    return np.where(wrong, np.array(CLASSES)[rng.integers(0, len(CLASSES), len(truth))], truth)


def run(index, cells, draws=400, seed=20260818):
    return scorer.score(index, cells, seed=seed, draws=draws, quantiles=[0.025, 0.975])


def comparison(result, x, y, population="primary"):
    (found,) = [c for c in result["populations"][population]["comparisons"]
                if (c["x"], c["y"]) == (x, y)]
    return found["metrics"]


def test_blocks_are_floor_e_and_floor_n_over_50_km():
    points = pd.DataFrame({"Easting": [49_999.9, 50_000.0, 99_999.0, 50_000.0],
                           "Northing": [6_549_999.0, 6_549_999.0, 6_549_999.0, 6_550_000.0]})
    codes, rows = scorer.resampling(points, seed=1, draws=3)
    expected = list(zip(np.floor(points["Easting"] / 50_000), np.floor(points["Northing"] / 50_000)))
    assert [codes[i] == codes[j] for i in range(4) for j in range(4)] == \
        [expected[i] == expected[j] for i in range(4) for j in range(4)]
    assert len(set(codes)) == 3 and rows.shape == (4, 3)


def test_row_zero_is_the_population_and_the_draws_are_seeded():
    points = make_index()
    codes, rows = scorer.resampling(points, seed=20260818, draws=50)
    assert rows[0].tolist() == list(range(8))
    np.testing.assert_array_equal(
        rows[1:], np.random.default_rng(20260818).integers(0, 8, size=(50, 8)))
    _, again = scorer.resampling(points, seed=20260818, draws=50)
    _, other = scorer.resampling(points, seed=1, draws=50)
    np.testing.assert_array_equal(rows, again)
    assert not np.array_equal(rows, other)


def test_identical_cells_differ_by_exactly_zero_in_every_paired_draw():
    index = make_index()
    shared = noisy(index, 0.4, seed=3)
    result = run(index, cells_from(index, {"im023_f5": shared, "im023_main": shared}))
    for metric in comparison(result, "im023_f5", "im023_main").values():
        assert metric["interval"] == [0.0, 0.0] and metric["undefined_draws"] == 0
        assert metric["shown"] is False and metric["conclusion"] == "no difference shown"


def test_the_same_draw_is_used_for_both_cells():
    """Paired: X − Y per draw equals the draw of X minus the same draw of Y."""
    index = make_index()
    cells = cells_from(index, {"im023_f5": noisy(index, 0.2, 1), "im023_main": noisy(index, 0.4, 2)})
    points, frames = scorer.align_cells(index, cells)
    codes, rows = scorer.resampling(points, seed=7, draws=200)
    x = scorer.metric_values(points, frames["im023_f5"], codes, rows)["overall_accuracy"]
    y = scorer.metric_values(points, frames["im023_main"], codes, rows)["overall_accuracy"]
    for draw in (1, 57, 200):
        picked = np.isin(codes, rows[draw])
        weights = np.bincount(rows[draw], minlength=rows.shape[1])[codes]
        for cell, values in (("im023_f5", x), ("im023_main", y)):
            correct = frames[cell]["pred_class"].to_numpy() == points["unified_class"].to_numpy()
            assert values[draw] == pytest.approx((correct * weights).sum() / weights.sum())
        assert picked.any()
    result = run(index, cells, draws=200, seed=7)
    assert comparison(result, "im023_f5", "im023_main")["overall_accuracy"]["interval"] == \
        pytest.approx(list(np.quantile((x - y)[1:], [0.025, 0.975])))


def test_difference_is_x_minus_y():
    index = make_index()
    truth = index["unified_class"].to_numpy()
    worse = np.where(truth == 1, 2, truth)          # every tallskog called granskog
    result = run(index, cells_from(index, {"im023_main": worse}))
    better = comparison(result, "im023_f5", "im023_main")["overall_accuracy"]
    assert better["difference"] == pytest.approx(better["x"] - better["y"])
    assert better["difference"] > 0
    assert better["interval"][0] > 0 and better["shown"] and better["conclusion"] == "X above Y"
    worse_first = run(index, cells_from(index, {"im023_f5": worse}))
    below = comparison(worse_first, "im023_f5", "im023_main")["overall_accuracy"]
    assert below["difference"] < 0 and below["interval"][1] < 0 and below["conclusion"] == "X below Y"


def test_seed_determinism():
    index = make_index(n_blocks=20)
    cells = cells_from(index, {"im023_f5": noisy(index, 0.3, 1), "im023_main": noisy(index, 0.3, 2)})
    first, second = run(index, cells), run(index, cells)
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)

    def intervals(result):
        return [metric["interval"] for metric in comparison(result, "im023_f5", "im023_main").values()]
    assert intervals(run(index, cells, seed=1)) != intervals(first)


def test_undefined_draws_leave_no_interval_and_no_conclusion():
    index = make_index()
    # 24 lövskog points (>= min_support), all in block 0, and main predicts it
    # only there: a draw without block 0 has neither lövskog truth nor a
    # lövskog prediction from main.
    index.loc[index["unified_class"] == 3, ["unified_class", "forest_dominant"]] = [10, None]
    index.loc[index["point_id"].isin([f"0-{i}" for i in range(24)]),
              ["unified_class", "forest_dominant"]] = [3, "lov"]
    result = run(index, cells_from(index, {"im023_f5": noisy(index, 0.3, 4)}))
    lov = comparison(result, "im023_f5", "im023_main")["f1_lövskog"]
    assert lov["support"] == 24 and lov["undefined_draws"] > 0
    assert lov["interval"] == [None, None] and lov["shown"] is None
    assert lov["conclusion"] == "no conclusion: undefined draws"
    assert lov["difference"] is not None             # the population itself is defined


def test_f1_is_amendment_1s_definition():
    assert scorer.f1_from_counts is sys.modules["score_nfi_amendment"].f1_from_counts
    codes = np.array([0, 0, 1])
    rows = np.array([[0, 1], [0, 0], [1, 1]])
    points = pd.DataFrame({"unified_class": [1, 2, 10], "forest_dominant": [None] * 3})
    frame = pd.DataFrame({"pred_class": [1, 1, 10], "frac_argmax": [1, 1, 1]})
    f1 = scorer.metric_values(points, frame, codes, rows)
    # Block 1 alone has neither tallskog nor granskog, truth or predicted: undefined.
    assert np.isnan(f1["f1_tallskog"][2]) and np.isnan(f1["f1_granskog"][2])
    # granskog has a truth point in block 0 but is never predicted: 0, not undefined.
    assert f1["f1_granskog"][:2].tolist() == [0.0, 0.0]
    assert f1["f1_tallskog"][0] == pytest.approx(2 / 3)


def test_zero_predictions_with_truth_present_give_f1_zero_not_undefined():
    index = make_index()
    truth = index["unified_class"].to_numpy()
    never_gran = np.where(truth == 2, 1, truth)
    result = run(index, cells_from(index, {"im023_main": never_gran}))
    gran = comparison(result, "im023_f5", "im023_main")["f1_granskog"]
    assert gran["y"] == 0.0 and gran["x"] == 1.0 and gran["difference"] == 1.0
    assert gran["undefined_draws"] == 0 and gran["interval"] == [1.0, 1.0]
    assert gran["shown"] and gran["conclusion"] == "X above Y"
    main = result["populations"]["primary"]["cells"]["im023_main"]
    # The validator's own per-class F1 agrees: 0 with no predictions.
    assert main["hard_28_folded"]["per_class"]["granskog"]["f1"] == main["compared_metrics"]["f1_granskog"] == 0.0


def test_cells_must_cover_the_identical_point_set():
    index = make_index()
    cells = cells_from(index, {})
    cells["r4"] = cells["r4"].iloc[1:]
    with pytest.raises(ValueError, match="identical point set: r4 and im023_f5 differ in 1"):
        run(index, cells)
    cells = cells_from(index, {})
    cells["im023_main"] = pd.concat([cells["im023_main"], cells["im023_main"].iloc[:1]])
    with pytest.raises(ValueError, match="repeated"):
        run(index, cells)


def test_points_must_be_the_index_points():
    index = make_index()
    with pytest.raises(ValueError, match="not in the index"):
        run(index.iloc[1:], cells_from(index, {}))
    with pytest.raises(ValueError, match="not the pre-registered"):
        run(index, {k: v for k, v in cells_from(index, {}).items() if k != "r4"})


@pytest.mark.parametrize("column,value", [
    ("unified_class", 10), ("tile_name", "another_tile"), ("Easting", 1.0), ("Northing", 1.0),
    ("tile_year", 1999), ("year_delta", 5), ("has_frame_2016", True),
])
def test_each_cell_must_carry_the_index_values(column, value):
    index = make_index()
    cells = cells_from(index, {})
    row = int(np.flatnonzero(~index["has_frame_2016"].to_numpy())[0])
    cells["im023_control"].loc[row, column] = value
    with pytest.raises(ValueError, match=f"im023_control: {column} differs from the index"):
        run(index, cells)


def test_unscored_index_points_are_exactly_the_crop_border():
    assert scorer.crop_window() == (4, 508)
    index = make_index()
    border = index["point_id"].isin(["0-0", "1-1", "2-2", "3-3", "4-4"])
    index.loc[border, "row"] = [3, 508, 100, 100, 0]
    index.loc[border, "col"] = [100, 100, 3, 508, 511]
    result = run(index, cells_from(index[~border], {}))
    assert (result["index_points"], result["scored_points"], result["unscored_index_points"]) == \
        (len(index), len(index) - 5, 5)
    assert result["crop_window"] == {"start": 4, "stop": 508}


def test_a_point_lost_inside_the_crop_cannot_pass_as_a_border_drop():
    index = make_index()
    with pytest.raises(ValueError, match="1 inside it unscored, 0 outside it scored"):
        run(index, cells_from(index.iloc[1:], {}))
    edge = index.copy()
    edge.loc[0, "row"] = 508
    with pytest.raises(ValueError, match="0 inside it unscored, 1 outside it scored"):
        run(edge, cells_from(index, {}))
    edge.loc[0, ["row", "col"]] = [4, 507]           # the window's own edges are inside
    assert run(edge, cells_from(index, {}))["unscored_index_points"] == 0


@pytest.mark.parametrize("support,scored", [(19, False), (20, True)])
def test_an_f1_below_min_support_gets_no_value_and_no_interval(support, scored):
    index = make_index()
    lov = np.flatnonzero(index["unified_class"].to_numpy() == 3)
    index.loc[lov[support:], ["unified_class", "forest_dominant"]] = [10, None]
    result = run(index, cells_from(index, {"im023_f5": noisy(index, 0.3, 9)}))
    population = result["populations"]["primary"]
    lov_f1 = comparison(result, "im023_f5", "im023_main")["f1_lövskog"]
    assert population["support"]["f1_lövskog"] == lov_f1["support"] == support
    if scored:
        assert lov_f1["interval"][0] is not None and lov_f1["x"] is not None
        assert population["cells"]["im023_f5"]["compared_metrics"]["f1_lövskog"] is not None
    else:
        assert lov_f1["x"] is None and lov_f1["difference"] is None
        assert lov_f1["interval"] == [None, None] and lov_f1["shown"] is None
        assert lov_f1["conclusion"] == "not scored: support 19 < min_support 20"
        assert population["cells"]["im023_f5"]["compared_metrics"]["f1_lövskog"] is None
        # The validator's own per-class report says the same.
        per_class = population["cells"]["im023_f5"]["hard_28_folded"]["per_class"]
        assert per_class["lövskog"]["status"] == "insufficient support"
    # The other F1s keep their intervals.
    assert comparison(result, "im023_f5", "im023_main")["f1_tallskog"]["interval"][0] is not None


def test_each_cell_reports_its_points_on_tiles_with_the_2016_frame():
    index = make_index()
    result = run(index, cells_from(index, {}))
    for population, mask in (("primary", np.ones(len(index), dtype=bool)),
                             ("year_matched", index["year_delta"].to_numpy() == 0)):
        present = int(index.loc[mask, "has_frame_2016"].sum())
        for cell in scorer.CELLS:
            assert result["populations"][population]["cells"][cell]["has_frame_2016"] == \
                {"present": present, "absent": int(mask.sum()) - present}


def test_year_matched_population_is_year_delta_zero():
    index = make_index()
    result = run(index, cells_from(index, {"im023_f5": noisy(index, 0.3, 5)}))
    year_matched = result["populations"]["year_matched"]
    assert result["populations"]["primary"]["points"] == len(index)
    assert year_matched["points"] == int((index["year_delta"] == 0).sum()) < len(index)
    accuracy = comparison(result, "im023_f5", "im023_main", "year_matched")["overall_accuracy"]
    subset = index["year_delta"].to_numpy() == 0
    pred = cells_from(index, {"im023_f5": noisy(index, 0.3, 5)})["im023_f5"]
    expected = (pred.loc[subset, "pred_class"] == index.loc[subset, "unified_class"]).mean()
    assert accuracy["x"] == pytest.approx(expected)


def test_compared_point_estimates_equal_the_validator_metrics():
    index = make_index()
    argmax = np.where(index["unified_class"].to_numpy() == 3, 1, 2)
    cells = cells_from(index, {"im023_f5": noisy(index, 0.3, 6)})
    cells["im023_f5"] = per_point(index, noisy(index, 0.3, 6), argmax)
    cell = run(index, cells)["populations"]["primary"]["cells"]["im023_f5"]
    hard, compared = cell["hard_28_folded"], cell["compared_metrics"]
    assert round(compared["overall_accuracy"], 4) == hard["overall_accuracy"]
    for name in ("tallskog", "granskog", "lövskog", "blandskog"):
        assert round(compared[f"f1_{name}"], 4) == hard["per_class"][name]["f1"]
    assert round(compared["fraction_argmax_agreement"], 4) == \
        cell["fraction"]["dominant_argmax"]["agreement"]
    assert "n_predicted_28" in cell["class_28_column"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_inputs(tmp_path: Path) -> tuple[list[str], Path]:
    index = make_index()
    index_path = tmp_path / "index.parquet"
    index.to_parquet(index_path, index=False)
    meta = tmp_path / "index.parquet.meta.json"
    meta.write_text(json.dumps({"index": {"sha256": sha(index_path)},
                                "counts": {"matches_preregistered": True}}))
    argv = ["score_lucas_heldout.py", "--index", str(index_path), "--index-meta", str(meta)]
    for cell, frame in cells_from(index, {"im023_f5": noisy(index, 0.2, 8)}).items():
        path = tmp_path / f"lucas-per-point-{cell}.parquet"
        frame.to_parquet(path, index=False)
        argv += ["--cell", f"{cell}={path}"]
    return argv, meta


def test_cli_writes_one_report_with_protocol_and_input_digests(tmp_path, monkeypatch):
    argv, _ = write_inputs(tmp_path)
    out = tmp_path / "scores.json"
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(out)])
    scorer.main()
    report = json.loads(out.read_text())
    assert report["protocol"]["bootstrap_seed"] == 20260818
    assert report["protocol"]["bootstrap_samples"] == 10000 and report["protocol"]["block_km"] == 50
    assert report["protocol"]["interval_quantiles"] == [0.025, 0.975]
    assert report["comparisons"] == ["im023_f5 - im023_main", "im023_f5 - r4",
                                     "im023_prithvi_f5 - im023_prithvi_control",
                                     "im023_prithvi_f5 - im023_f5"]
    assert set(report["inputs"]["per_point"]) == set(scorer.CELLS)
    assert report["inputs"]["index"]["sha256"] == sha(tmp_path / "index.parquet")
    assert set(report["populations"]) == {"primary", "year_matched"}
    for population in report["populations"].values():
        assert len(population["comparisons"]) == 4
        for entry in population["comparisons"]:
            assert list(entry["metrics"]) == list(scorer.METRICS)
    with pytest.raises(SystemExit, match="refusing to overwrite"):
        scorer.main()


def test_cli_refuses_an_index_its_sidecar_does_not_certify(tmp_path, monkeypatch):
    argv, meta = write_inputs(tmp_path)
    meta.write_text(json.dumps({"index": {"sha256": "0" * 64},
                                "counts": {"matches_preregistered": True}}))
    monkeypatch.setattr(sys, "argv", argv + ["--out", str(tmp_path / "scores.json")])
    with pytest.raises(ValueError, match="sidecar"):
        scorer.main()
    assert not (tmp_path / "scores.json").exists()


def test_cli_needs_each_cell_exactly_once(tmp_path, monkeypatch):
    argv, _ = write_inputs(tmp_path)
    monkeypatch.setattr(sys, "argv", argv[:-2] + ["--out", str(tmp_path / "scores.json")])
    with pytest.raises(SystemExit):
        scorer.main()
