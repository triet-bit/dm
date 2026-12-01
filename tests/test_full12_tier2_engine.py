"""Scope, seed, cache and worker regression tests for the locked Tier2 execution."""

from pathlib import Path
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import full12_tier2_engine as engine
import run_full12_weighting_pilot as numeric
from full12_tier1_engine import digest, read_json
from full12_weighting_io import checksum
from instacart_mining.weighting.feature_spaces import FEATURES, group_weights
from style_experiment_io import save_json


@pytest.fixture
def fixture_root(tmp_path):
    source = Path(engine.__file__).parent
    directory = tmp_path / "src/instacart_mining/weighting"
    directory.mkdir(parents=True)
    for name in ("feature_spaces.py", "tier2_rules.py"):
        (directory / name).write_bytes((source / "instacart_mining/weighting" / name).read_bytes())
    selection = tmp_path / engine.SELECTION
    selection.mkdir(parents=True)
    save_json(selection / "adaptive_manifest.json", {"fixture": True})
    save_json(
        selection / "tier2_selection_rules.json",
        {
            "rules_code_sha256": checksum(directory / "tier2_rules.py"),
            "adaptive_manifest_sha256": checksum(selection / "adaptive_manifest.json"),
        },
    )
    rng = np.random.default_rng(42)
    raw = rng.normal(size=(70, 12))
    evaluation = rng.normal(size=(24, 12))
    fit_ids = pd.Index(range(100, 170), name="user_id")
    eval_ids = pd.Index(range(200, 224), name="user_id")
    for name, number in (("full_train", 70), ("resample_42", 56)):
        scaler = StandardScaler().fit(raw[:number])
        engine.write_scope(
            tmp_path,
            name,
            scaler.transform(raw[:number]),
            scaler.transform(evaluation),
            fit_ids[:number],
            eval_ids,
            eval_ids[:20],
            np.arange(2, 26),
            scaler,
            {"fixture": "raw"},
        )
    (tmp_path / engine.OUTPUT / "distance_work").mkdir()
    return tmp_path


def spec(root: Path, scope: str, features=FEATURES, seed=42, slot="S1") -> dict:
    weights = group_weights(features, 0)
    key = {
        "scope": scope,
        "features": list(features),
        "weights": weights,
        "seed": seed,
        "scope_sha256": checksum(root / engine.OUTPUT / "prepared" / scope / "manifest.json"),
    }
    return {
        "features": list(features),
        "weights": weights,
        "alpha": 0,
        "algorithm": "KMeans",
        "k": 2,
        "covariance_type": None,
        "slot": slot,
        "model_params": {
            "n_init": 1,
            "max_iter": 100,
            "tol": 0.0001,
            "init": "k-means++",
            "algorithm": "lloyd",
        },
        "canonical_key_sha256": digest(key),
        "canonical_key": key,
        "run_id": "run_" + digest(key)[:16],
        "seed": seed,
        "model_seed": seed,
        "scope": scope,
        "sampling_seed": 42 if scope.startswith("resample") else None,
        "phase": "resampling" if scope.startswith("resample") else "confirmation",
        "stage": "fixture",
        "label": slot,
        "feature_set_id": digest(list(features))[:16],
        "feature_count": len(features),
        "groups_present": {},
        "weight_policy": "rebalanced",
    }


def job(root: Path, specs: list[dict], name: str, baseline=None) -> Path:
    scope = specs[0]["scope"]
    cache = root / engine.OUTPUT / "distance_work"
    references = engine.write_references(root, "full_train", cache / "full_train")
    view = engine.prepare_view(root, scope, specs[0])
    path = root / engine.OUTPUT / f"{name}.json"
    save_json(
        path,
        {
            "root": str(root),
            "engine": engine.engine_signature(root),
            "scope": scope,
            "reference_scope": "full_train",
            "specs": specs,
            "view_directory": str(view),
            "references": references,
            "baseline_paths": baseline or {},
            "cache_directory": str(cache),
        },
    )
    return path


def test_resampling_membership_has_known_order_floor_and_fixed_model_seed(fixture_root):
    memberships = engine.resample_memberships(pd.Index(range(1, 11)))
    assert memberships[42].tolist() == [6, 7, 1, 8, 4, 3, 5, 10]
    assert all(len(ids) == 8 and ids.is_unique for ids in memberships.values())
    roles = [
        {
            key: value
            for key, value in spec(fixture_root, "full_train").items()
            if key
            in (
                "features",
                "weights",
                "alpha",
                "algorithm",
                "k",
                "covariance_type",
                "model_params",
                "run_id",
                "slot",
            )
        }
    ]
    # Only schema is needed to inspect expansion; no extra cache/model is fitted here.
    source = read_json(fixture_root / engine.OUTPUT / "prepared/resample_42/manifest.json")
    for seed in range(43, 52):
        directory = fixture_root / engine.OUTPUT / "prepared" / f"resample_{seed}"
        directory.mkdir()
        save_json(directory / "manifest.json", source)
    runs = engine.expand_official_runs(fixture_root, {"shortlist": roles})
    assert len(runs) == 13
    assert {s["seed"] for s in runs if s["phase"] == "confirmation"} == {42, 43, 44}
    resamples = [s for s in runs if s["phase"] == "resampling"]
    assert {s["seed"] for s in resamples} == {42}
    assert {s["sampling_seed"] for s in resamples} == set(range(42, 52))


def test_weighted_view_is_persisted_and_corruption_rejected(fixture_root):
    selected = spec(fixture_root, "full_train", FEATURES[:2])
    selected["weights"] = group_weights(FEATURES[:2], 1)
    directory = engine.prepare_view(fixture_root, "full_train", selected)
    original = np.load(fixture_root / engine.OUTPUT / "prepared/full_train/fit.npy")
    np.testing.assert_allclose(
        np.load(directory / "fit.npy"), original[:, :2] / np.sqrt(2), rtol=1e-15
    )
    with (directory / "fit.npy").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="hash differs"):
        engine.prepare_view(fixture_root, "full_train", selected)


def test_reference_scaler_is_separate_from_resample_native_geometry(fixture_root):
    selected = spec(fixture_root, "resample_42")
    path = job(fixture_root, [selected], "resample_job")
    engine.execute_job(path)
    row, labels, directory = engine.collect_run(fixture_root, selected)
    own = np.load(fixture_root / engine.OUTPUT / "prepared/resample_42/sample.npy")
    fixed = np.load(fixture_root / engine.OUTPUT / "prepared/full_train/sample.npy")
    sample_labels = labels[:20]
    assert row["native"]["silhouette_mean"] == pytest.approx(silhouette_score(own, sample_labels))
    assert row["scoring_R0"]["silhouette_mean"] == pytest.approx(
        silhouette_score(fixed, sample_labels)
    )
    assert joblib.load(directory / "model.joblib").random_state == 42
    assert read_json(path.with_suffix(".result.json"))["native_distance_builds"] == 1


def test_worker_reuses_one_native_matrix_for_seeds_and_resumes_without_fitting(fixture_root):
    baselines = [spec(fixture_root, "full_train", seed=seed) for seed in (42, 43)]
    engine.execute_job(job(fixture_root, baselines, "baseline"))
    paths = {
        str(s["seed"]): str(engine.collect_run(fixture_root, s)[2] / "labels.npy")
        for s in baselines
    }
    selected = [
        spec(fixture_root, "full_train", FEATURES[:2], seed=seed, slot="S4") for seed in (42, 43)
    ]
    path = job(fixture_root, selected, "selected", paths)
    frozen_signature = engine.engine_signature(fixture_root)
    with patch.object(engine, "engine_signature", return_value=frozen_signature):
        with patch.object(
            numeric, "_write_distance_matrix", wraps=numeric._write_distance_matrix
        ) as write:
            engine.execute_job(path)
    assert write.call_count == 1
    before = {
        s["run_id"]: checksum(engine.collect_run(fixture_root, s)[2] / "checkpoint.json")
        for s in selected
    }
    resumed = path.with_name("resume.json")
    save_json(resumed, read_json(path))
    with patch.object(KMeans, "fit", side_effect=AssertionError("No refit")):
        engine.execute_job(resumed)
    assert read_json(resumed.with_suffix(".result.json"))["new_fit_calls"] == 0
    assert before == {
        s["run_id"]: checksum(engine.collect_run(fixture_root, s)[2] / "checkpoint.json")
        for s in selected
    }


def test_worker_rejects_model_payload_tamper_without_refitting(fixture_root):
    selected = spec(fixture_root, "full_train")
    path = job(fixture_root, [selected], "model")
    engine.execute_job(path)
    directory = engine.collect_run(fixture_root, selected)[2]
    with (directory / "model.joblib").open("ab") as stream:
        stream.write(b"corrupt")
    with patch.object(KMeans, "fit", side_effect=AssertionError("No refit")):
        with pytest.raises(ValueError, match="output hash differs"):
            engine.execute_job(path)


def test_worker_subprocess_uses_frozen_job_schema(fixture_root):
    import os
    import subprocess
    import sys

    selected = spec(fixture_root, "full_train")
    path = job(fixture_root, [selected], "subprocess")
    cli = Path(engine.__file__).parent / "run_full12_tier2.py"
    result = subprocess.run(
        [sys.executable, str(cli), "--worker-job", str(path)],
        env={**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"},
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stderr
    assert engine.collect_run(fixture_root, selected)[0]["converged"]
