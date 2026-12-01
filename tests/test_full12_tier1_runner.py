"""Regression checks for Tier1 compatibility, interruption and shared distance execution."""

from contextlib import ExitStack
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans

import full12_tier1_engine as engine
import run_full12_weighting_pilot as pilot
from full12_weighting_io import checksum, hash_ids
from instacart_mining.weighting.feature_spaces import FEATURES, group_weights
from run_full12_weighting_tier1 import exclusive_runner, monitor_worker
from style_experiment_io import save_json


def make_spec(features: tuple[str, ...], k: int) -> dict:
    weights = group_weights(features, 0)
    feature_set = engine.digest({"features": features, "weights": weights})[:16]
    params = {"init": "k-means++", "algorithm": "lloyd", "n_init": 1, "max_iter": 100, "tol": 1e-4}
    key = {"features": features, "k": k, "params": params}
    return {
        "features": list(features),
        "weights": weights,
        "algorithm": "KMeans",
        "k": k,
        "covariance_type": None,
        "alpha": 0,
        "weight_policy": "rebalanced",
        "seed": 42,
        "model_params": params,
        "canonical_key": key,
        "canonical_key_sha256": engine.digest(key),
        "run_id": engine.digest(key)[:16],
        "feature_set_id": feature_set,
        "feature_count": len(features),
        "groups_present": {},
        "stage": "fixture",
        "label": "fixture",
    }


@pytest.fixture
def context(tmp_path):
    rng = np.random.default_rng(42)
    directory = tmp_path / engine.PILOT
    directory.mkdir(parents=True)
    output = tmp_path / engine.TIER1
    output.mkdir(parents=True)
    matrices = {"fit": rng.normal(size=(70, 12)), "screen": rng.normal(size=(30, 12))}
    matrices["sample"] = matrices["screen"][:20].copy()
    ids = {
        "fit": pd.Index(range(70)),
        "screen": pd.Index(range(70, 100)),
        "sample": pd.Index(range(70, 90)),
    }
    specs = [make_spec(FEATURES, k) for k in (2, 3)]
    specs += [make_spec(FEATURES[:2], k) for k in (2, 3)]
    joblib.dump({"fixture_scaler": True}, directory / "inner_scaler.joblib")
    references = {}
    cache = directory / pilot.DISTANCE_DIR
    cache.mkdir()
    for name, alpha in (("R0", 0), ("R1", 1)):
        weights = group_weights(FEATURES, alpha)
        matrix = matrices["sample"] * np.asarray([weights[f] for f in FEATURES])
        path = cache / f"{name}.npy"
        pilot._write_distance_matrix(path, matrix)
        references[name] = {"file": path.name, "sha256": checksum(path), "weights": weights}
    save_json(
        cache / "references_manifest.json",
        {
            "sample_ids_sha256": hash_ids(ids["sample"]),
            "references": references,
            "scaler_sha256": checksum(directory / "inner_scaler.joblib"),
        },
    )
    return {
        "root": tmp_path,
        "pilot": directory,
        "output": output,
        "matrices": matrices,
        "ids": ids,
        "positions": np.arange(20),
        "runs": specs,
        "signature": {"protocol": "fixture"},
        "n_orders": np.arange(2, 32),
        "inputs": {},
    }


def empty_audit(context):
    return {"consumer_signature": context["signature"], "runs": {}}


def test_schedule_keeps_all_k_and_covariances_in_one_representation():
    specs = [
        make_spec(FEATURES[:2], 2),
        make_spec(FEATURES, 3),
        make_spec(FEATURES[:2], 3),
        make_spec(FEATURES, 2),
    ]
    groups = engine.representation_schedule(specs)
    assert [s["k"] for s in groups[0]] == [2, 3]
    assert groups[0][0]["features"] == list(FEATURES)
    assert [s["k"] for s in groups[1]] == [2, 3]


def test_worker_rejects_mixed_feature_spaces(context):
    with pytest.raises(ValueError, match="exactly one feature representation"):
        engine.execute_representation(context, context["runs"], empty_audit(context))


def test_shared_distance_and_resume_never_refit_completed_models(context):
    audit = empty_audit(context)
    engine.execute_representation(context, context["runs"][:2], audit)
    with patch.object(pilot, "_write_distance_matrix", wraps=pilot._write_distance_matrix) as write:
        result = engine.execute_representation(context, context["runs"][2:], audit)
    assert write.call_count == 1
    assert result["fitted"] == 2 and result["native_distance_builds"] == 1
    assert not list((context["output"] / pilot.DISTANCE_DIR).glob("native-*"))
    with patch.object(KMeans, "fit", side_effect=AssertionError("Unexpected refit")):
        with patch.object(pilot, "_write_distance_matrix", side_effect=AssertionError("Rebuild")):
            resumed = engine.execute_representation(context, context["runs"][2:], audit)
    assert resumed == {"reused": 2, "fitted": 0, "native_distance_builds": 0}


def test_shared_representation_matches_original_pilot_fit_and_scoring(context):
    audit = empty_audit(context)
    spec = context["runs"][2]
    engine.execute_representation(context, context["runs"][:2], audit)
    engine.execute_representation(context, [spec], audit)
    shared_row, shared_labels = engine.load_completed(context, spec, audit)
    legacy_output = context["root"] / "original_execution"
    (legacy_output / pilot.DISTANCE_DIR).mkdir(parents=True)
    baseline = engine.load_completed(context, context["runs"][0], audit)[1]
    with ExitStack() as stack:
        references = engine.open_references(context, stack)
        original_row, original_labels = pilot._run_one(
            spec,
            {"kmeans": spec["model_params"]},
            context["matrices"]["fit"],
            context["matrices"]["screen"],
            context["matrices"]["sample"],
            references,
            context["n_orders"],
            baseline,
            legacy_output,
            context["signature"],
            {"max_active_bytes": 0},
        )
    np.testing.assert_array_equal(shared_labels, original_labels)
    for name in ("native", "scoring_R0", "scoring_R1"):
        for metric in ("silhouette_mean", "silhouette_median", "silhouette_negative_fraction"):
            assert shared_row[name][metric] == pytest.approx(original_row[name][metric])
    for metric in ("DBI_native", "DBI_R0", "DBI_R1", "ARI_to_Full12_KMeans_W0"):
        assert shared_row[metric] == pytest.approx(original_row[metric])


def test_interrupted_representation_preserves_first_fit_and_resumes_remainder(context):
    audit = empty_audit(context)
    original = pilot._run_one
    calls = []

    def interrupt_second(spec, *args, **kwargs):
        calls.append(spec["run_id"])
        if len(calls) == 2:
            raise KeyboardInterrupt("Fixture interruption")
        return original(spec, *args, **kwargs)

    with patch.object(pilot, "_run_one", side_effect=interrupt_second):
        with pytest.raises(KeyboardInterrupt):
            engine.execute_representation(context, context["runs"][:2], audit)
    assert engine.load_completed(context, context["runs"][0], audit) is not None
    assert engine.load_completed(context, context["runs"][1], audit) is None
    with patch.object(KMeans, "fit", autospec=True, side_effect=KMeans.fit) as fit:
        result = engine.execute_representation(context, context["runs"][:2], audit)
    assert fit.call_count == 1
    assert result["reused"] == 1 and result["fitted"] == 1


def test_corrupt_checkpoint_stops_instead_of_silently_refitting(context):
    audit = empty_audit(context)
    spec = context["runs"][0]
    engine.execute_representation(context, [spec], audit)
    labels_path = context["output"] / "runs" / spec["run_id"] / "labels.npy"
    with labels_path.open("ab") as stream:
        stream.write(b"corrupt")
    with patch.object(KMeans, "fit", side_effect=AssertionError("Unexpected refit")):
        with pytest.raises(ValueError, match="output hash differs"):
            engine.execute_representation(context, [spec], audit)


def test_iteration_limit_is_preserved_and_blocks_completion(context):
    spec = context["runs"][0]
    spec["model_params"]["max_iter"] = 1
    audit = empty_audit(context)
    with pytest.raises(ValueError, match="did not converge"):
        engine.execute_representation(context, [spec], audit)
    directory = context["output"] / "runs" / spec["run_id"]
    metrics = engine.read_json(directory / "metrics.json")
    assert metrics["iteration_limit_reached"] and not metrics["converged"]
    assert (directory / "failure.json").is_file()
    with pytest.raises(ValueError, match="Nonconverged"):
        engine.load_completed(context, spec, audit)


def test_legacy_reuse_keeps_producer_hash_and_rejects_stale_audit(context):
    spec = context["runs"][0]
    audit = empty_audit(context)
    engine.execute_representation(context, [spec], audit)
    source = context["output"] / "runs" / spec["run_id"]
    destination = context["pilot"] / "runs" / spec["run_id"]
    destination.parent.mkdir()
    source.rename(destination)
    checkpoint_path = destination / "checkpoint.json"
    checkpoint = engine.read_json(checkpoint_path)
    checkpoint["signature"] = {"code_hash": "original-pilot-producer"}
    save_json(checkpoint_path, checkpoint)
    original_hash = checksum(checkpoint_path)
    audit["runs"][spec["run_id"]] = {
        "checkpoint_sha256": original_hash,
        "producer_signature": checkpoint["signature"],
    }
    with patch.object(KMeans, "fit", side_effect=AssertionError("Unexpected refit")):
        assert engine.execute_representation(context, [spec], audit)["reused"] == 1
    assert checksum(checkpoint_path) == original_hash
    audit["consumer_signature"] = {"protocol": "changed"}
    with pytest.raises(ValueError, match="stale"):
        engine.load_completed(context, spec, audit)


def test_reference_scaler_mismatch_rejected(context):
    joblib.dump({"fixture_scaler": "changed"}, context["pilot"] / "inner_scaler.joblib")
    with ExitStack() as stack, pytest.raises(ValueError, match="scaler differs"):
        engine.open_references(context, stack)


def test_real_worker_process_fits_fixture_then_reuses_both_checkpoints(context):
    import os
    import shutil
    import subprocess
    import sys

    root = context["root"]
    source = Path(engine.__file__).parent / "instacart_mining/weighting/feature_spaces.py"
    target = root / "src/instacart_mining/weighting/feature_spaces.py"
    target.parent.mkdir(parents=True)
    shutil.copy2(source, target)
    context["signature"] = {"numerical_protocol_sha256": engine.protocol_hash(root)}
    save_json(context["output"] / "pilot_compatibility.json", empty_audit(context))
    save_json(
        context["output"] / "experiment_manifest.json",
        {
            "signature": context["signature"],
            "runs": context["runs"],
        },
    )
    matrix_hashes = {}
    id_hashes = {}
    for name, file, id_file in (
        ("fit", "inner_fit_full12.npy", "inner_fit_ids.csv"),
        ("screen", "inner_screen_full12.npy", "inner_screen_ids.csv"),
        ("sample", "inner_screen_sample_full12.npy", "inner_screen_sample_ids.csv"),
    ):
        np.save(context["pilot"] / file, context["matrices"][name], allow_pickle=False)
        pd.DataFrame({"user_id": context["ids"][name]}).to_csv(
            context["pilot"] / id_file, index=False
        )
        matrix_hashes[name] = checksum(context["pilot"] / file)
        id_hashes[name] = checksum(context["pilot"] / id_file)
    orders = context["output"] / "inner_screen_n_orders.npy"
    np.save(orders, context["n_orders"], allow_pickle=False)
    job = context["output"] / "fixture_job.json"
    save_json(
        job,
        {
            "root": str(root),
            "signature": context["signature"],
            "inputs": {},
            "run_ids": [s["run_id"] for s in context["runs"][:2]],
            "matrix_hashes": matrix_hashes,
            "id_file_hashes": id_hashes,
            "n_orders_sha256": checksum(orders),
        },
    )
    command = [
        sys.executable,
        str(Path(engine.__file__).parent / "run_full12_weighting_tier1.py"),
        "--worker-job",
        str(job),
    ]
    environment = {**os.environ, "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1"}
    subprocess.run(command, env=environment, check=True, capture_output=True, timeout=30)
    first = engine.read_json(job.with_suffix(".result.json"))
    assert first["fitted"] == 2
    payloads = {p: checksum(p) for p in (context["output"] / "runs").rglob("*") if p.is_file()}
    subprocess.run(command, env=environment, check=True, capture_output=True, timeout=30)
    assert engine.read_json(job.with_suffix(".result.json"))["reused"] == 2
    assert all(checksum(path) == expected for path, expected in payloads.items())


def test_output_lock_prevents_two_batch_runners(tmp_path):
    with exclusive_runner(tmp_path):
        with pytest.raises(RuntimeError, match="Another Tier1 runner"):
            with exclusive_runner(tmp_path):
                pass


@pytest.mark.parametrize("resource", ["memory", "time"])
def test_resource_guard_terminates_worker_without_fitting(tmp_path, resource):
    import sys

    class Monitor:
        peak_rss_bytes = 2 if resource == "memory" else 0

        def _sample(self):
            pass

    deadline = perf_counter() - 1 if resource == "time" else perf_counter() + 10
    expected = MemoryError if resource == "memory" else TimeoutError
    with pytest.raises(expected):
        monitor_worker(
            [sys.executable, "-c", "import time; time.sleep(10)"],
            Monitor(),
            1,
            deadline,
            Path(tmp_path / "worker.log"),
        )
