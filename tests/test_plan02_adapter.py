"""Production recipe adapter checks using tiny checksummed native fixtures."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import prepare_plan02_inputs as adapter
from instacart_mining.evaluation.plan02_runner import digest, load_inputs
from style_experiment_io import checksum


@pytest.fixture
def fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path, dict]:
    monkeypatch.setattr(adapter, "ROOT", tmp_path)
    upstream = tmp_path / "published"
    upstream.mkdir()

    def descriptor(name: str) -> dict:
        path = upstream / name
        return {"path": name, "sha256": checksum(path)}

    fit_ids, eval_ids = [11, 9, 6, 17], [200, 180, 100, 220]
    for scope, ids in (("fit", fit_ids), ("eval", eval_ids)):
        pd.DataFrame({"user_id": ids, "n_orders": [3, 4, 9, 12]}).to_csv(
            upstream / f"{scope}.csv",
            index=False,
        )
        np.save(upstream / f"{scope}.npy", np.arange(12).reshape(4, 3).astype(float))
    pd.DataFrame({"user_id": [220, 200, 100]}).to_csv(upstream / "metric.csv", index=False)
    pipeline = {
        "transform": {"source": "published"},
        "scaler": {"source": "published"},
        "weights": [1, 1],
        "fit_ids_sha256": digest(fit_ids),
        "source_sha256": "raw",
    }
    recipe = {
        "schema_version": 1,
        "status": "complete",
        "approved": True,
        "prior_only": True,
        "fit_scope": "train",
        "eval_scope": "validation",
        "fit_ids": descriptor("fit.csv"),
        "eval_ids": descriptor("eval.csv"),
        "metric_ids": descriptor("metric.csv"),
        "representations": [
            {
                "id": "arbitrary_rep",
                "baseline": True,
                "columns": ["foo", "bar"],
                "column_indices": [2, 0],
                "rationale": "Approved upstream selection",
                "pipeline": pipeline,
                "matrix": {"fit": descriptor("fit.npy"), "eval": descriptor("eval.npy")},
            }
        ],
    }
    path = upstream / "recipe.json"
    path.write_text(json.dumps(recipe))
    return path, tmp_path / "artifacts/compact/plan02/inputs/run", recipe


def test_adapter_preserves_values_ids_and_sources(fixture: tuple) -> None:
    path, output, recipe = fixture
    before = {p: checksum(p) for p in path.parent.iterdir()}
    manifest = adapter.prepare_inputs(path, output)
    spec, reps = load_inputs(manifest)
    data = reps["arbitrary_rep"]["data"]
    np.testing.assert_array_equal(data["fit"], np.arange(12).reshape(4, 3)[:, [2, 0]])
    np.testing.assert_array_equal(data["fit_ids"], [11, 9, 6, 17])
    np.testing.assert_array_equal(data["score_positions"], [3, 0, 2])
    assert spec["references"]["R0"] == spec["representations"][0]["matrix"]
    assert before == {p: checksum(p) for p in path.parent.iterdir()}
    with pytest.raises(ValueError, match="already exists"):
        adapter.prepare_inputs(path, output)


@pytest.mark.parametrize(
    "field,value",
    [("status", "partial"), ("approved", False), ("eval_scope", "test"), ("prior_only", False)],
)
def test_rejects_unapproved_or_test(fixture: tuple, field: str, value: object) -> None:
    path, output, recipe = fixture
    recipe[field] = value
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError):
        adapter.prepare_inputs(path, output)
    assert not output.exists()


def test_checksums_and_fit_hash_are_enforced(fixture: tuple) -> None:
    path, output, recipe = fixture
    recipe["representations"][0]["pipeline"]["fit_ids_sha256"] = "wrong"
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError, match="fit_ids_sha256"):
        adapter.prepare_inputs(path, output)
    recipe["representations"][0]["pipeline"]["fit_ids_sha256"] = digest([11, 9, 6, 17])
    path.write_text(json.dumps(recipe))
    np.save(path.parent / "fit.npy", np.ones((4, 3)))
    with pytest.raises(ValueError, match="checksum"):
        adapter.prepare_inputs(path, output)
    assert not output.exists()


@pytest.mark.parametrize("bad", ["missing_metric", "nonfinite", "overlap", "duplicate"])
def test_invalid_values_and_id_alignment(fixture: tuple, bad: str) -> None:
    path, output, recipe = fixture
    if bad == "nonfinite":
        source = path.parent / "fit.npy"
        np.save(source, np.full((4, 3), np.nan))
        recipe["representations"][0]["matrix"]["fit"]["sha256"] = checksum(source)
    else:
        key = "metric_ids" if bad in ("missing_metric", "duplicate") else "eval_ids"
        source = path.parent / recipe[key]["path"]
        frame = pd.read_csv(source)
        frame.loc[0, "user_id"] = {
            "missing_metric": 999,
            "overlap": 11,
            "duplicate": frame.loc[1, "user_id"],
        }[bad]
        frame.to_csv(source, index=False)
        recipe[key]["sha256"] = checksum(source)
    path.write_text(json.dumps(recipe))
    with pytest.raises(ValueError):
        adapter.prepare_inputs(path, output)
    assert not output.exists()


def test_r1_provenance_and_geometry(fixture: tuple) -> None:
    path, output, recipe = fixture
    pipeline = dict(recipe["representations"][0]["pipeline"], weights=[4, 1])
    recipe["references"] = {
        "R1": {
            "eval": recipe["representations"][0]["matrix"]["eval"],
            "column_indices": [1, 0],
            "pipeline": pipeline,
            "rationale": "Approved fixed reference",
        }
    }
    path.write_text(json.dumps(recipe))
    manifest = adapter.prepare_inputs(path, output)
    spec, _ = load_inputs(manifest)
    with np.load(output / spec["references"]["R1"]["path"]) as archive:
        np.testing.assert_array_equal(archive["eval"], np.arange(12).reshape(4, 3)[:, [1, 0]])


def test_output_location_is_restricted(fixture: tuple) -> None:
    path, output, recipe = fixture
    with pytest.raises(ValueError, match="Production output"):
        adapter.prepare_inputs(path, path.parent / "output")


def test_preserves_explicit_resource_contract(fixture: tuple) -> None:
    path, output, recipe = fixture
    recipe["resources"] = {
        "approved": True,
        "memory_quota_bytes": 1234567,
        "approval_provenance": "coordinator decision",
    }
    path.write_text(json.dumps(recipe))
    manifest = adapter.prepare_inputs(path, output)
    spec, _ = load_inputs(manifest)
    assert spec["resources"] == recipe["resources"]


def test_missing_resources_are_not_invented(fixture: tuple) -> None:
    path, output, _ = fixture
    manifest = adapter.prepare_inputs(path, output)
    spec, _ = load_inputs(manifest)
    assert "resources" not in spec


@pytest.mark.parametrize("invalid", [None, "key", "labels", "ids", "centers"])
def test_reuse_replay_and_normalized_key(fixture: tuple, invalid: str | None) -> None:
    from sklearn.metrics import pairwise_distances_argmin

    from instacart_mining.evaluation.plan02_runner import model_key

    path, output, recipe = fixture
    preliminary = adapter.prepare_inputs(path, output.with_name("preliminary"))
    _, reps = load_inputs(preliminary)
    rep = reps["arbitrary_rep"]
    data = rep["data"]
    centers = data["fit"][[0, -1]].copy()
    reuse = {"centers": centers}
    for scope in ("fit", "eval"):
        reuse[f"{scope}_ids"] = data[f"{scope}_ids"].copy()
        reuse[f"{scope}_labels"] = pairwise_distances_argmin(data[scope], centers)
    if invalid == "labels":
        reuse["fit_labels"][0] = 1 - reuse["fit_labels"][0]
    if invalid == "ids":
        reuse["fit_ids"][0] = 9999
    if invalid == "centers":
        reuse["centers"][0, 0] = np.nan
    source = path.parent / "model.npz"
    np.savez_compressed(source, **reuse)
    key = model_key(rep["geometry"], 2) if invalid != "key" else "wrong"
    recipe["representations"][0]["reuse"] = {
        "2": {"path": source.name, "sha256": checksum(source), "model_key": key},
    }
    path.write_text(json.dumps(recipe))
    if invalid:
        with pytest.raises(ValueError, match="Reuse"):
            adapter.prepare_inputs(path, output)
        assert not (output / "upstream.json").exists()
    else:
        manifest = adapter.prepare_inputs(path, output)
        spec, packaged = load_inputs(manifest)
        entry = spec["representations"][0]["reuse"]["2"]
        assert entry["model_key"] == model_key(packaged["arbitrary_rep"]["geometry"], 2)
        assert checksum(output / entry["path"]) == checksum(source)


def test_single_h2_packages_independent_historical_references(fixture):
    from instacart_mining.evaluation.plan02_runner import H2_FEATURES

    path, output, recipe = fixture
    rep = recipe["representations"][0]
    historical_pipeline = dict(rep["pipeline"], source_sha256="historical")
    recipe["references"] = {
        name: dict(
            fit=rep["matrix"]["fit"],
            eval=rep["matrix"]["eval"],
            column_indices=[1, 0],
            pipeline=historical_pipeline,
            rationale="Historical read-only reference",
        )
        for name in ("R0", "R1")
    }
    for scope in ("fit", "eval"):
        target = path.parent / f"h2_{scope}.npy"
        np.save(target, np.arange(36, dtype=float).reshape(4, 9))
        rep["matrix"][scope] = dict(path=target.name, sha256=checksum(target))
    rep.update(id="H2", baseline=False, columns=H2_FEATURES)
    rep.pop("column_indices")
    rep["pipeline"] = dict(rep["pipeline"], weights=[1] * 9, source_sha256="H2")
    recipe["representation_mode"] = "single_h2"
    path.write_text(json.dumps(recipe))
    manifest = adapter.prepare_inputs(path, output)
    spec, reps = load_inputs(manifest)
    assert list(reps) == ["H2"]
    assert spec["references"]["R0"]["source_sha256"] == "historical"
    assert spec["references"]["R0"]["path"] != spec["representations"][0]["matrix"]["path"]
    assert reps["H2"]["data"]["eval"].shape[1] == 9
