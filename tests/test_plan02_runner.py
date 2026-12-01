"""Dependency gates, integrity and tiny end-to-end Plan02 runs."""

import json

import numpy as np
import pytest

from instacart_mining.evaluation.plan02_runner import (
    Experiment,
    digest,
    load_inputs,
    make_toy,
    model_key,
)


def test_missing_upstream_is_gate(tmp_path):
    with pytest.raises(ValueError, match="published"):
        load_inputs(tmp_path / "missing.json")


def test_contract_rejects_unpublished_overlap_and_tampering(tmp_path):
    path = make_toy(tmp_path / "input")
    spec, reps = load_inputs(path)
    assert spec["status"] == "complete"
    assert len(reps) == 1
    data = json.loads(path.read_text())
    data["status"] = "partial"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="published"):
        load_inputs(path)
    data["status"] = "complete"
    path.write_text(json.dumps(data))
    matrix = path.parent / data["representations"][0]["matrix"]["path"]
    matrix.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load_inputs(path)


def test_model_key_binds_geometry_ids_versions():
    key = model_key({"matrix_sha256": "x", "pipeline": {"weights": [1]}}, 2)
    assert key != model_key({"matrix_sha256": "y", "pipeline": {"weights": [1]}}, 2)
    assert key != model_key({"matrix_sha256": "x", "pipeline": {"weights": [1]}}, 3)
    assert digest({"b": 1, "a": 2}) == digest({"a": 2, "b": 1})


def test_tiny_smoke_resume_and_gates(tmp_path):
    path = make_toy(tmp_path / "input")
    run = Experiment(path, tmp_path / "run", toy=True)
    preflight = run.preflight()
    assert preflight["fit_upper_bound"] == 322
    with pytest.raises(ValueError, match="lock"):
        run.nulls()
    run.pca()
    registry = json.loads((tmp_path / "run/representation_registry.json").read_text())
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            {
                "status": "approved",
                "registry_sha256": digest(registry),
                "representations": ["baseline"],
                "rationale": "toy protocol check",
            }
        )
    )
    run.lock(lock)
    run.tendency()
    run.nulls()
    run.report()
    checkpoints = sorted((tmp_path / "run/checkpoints").glob("*.json"))
    before = {p.name: p.read_bytes() for p in checkpoints}
    run.pca()
    run.tendency()
    run.nulls()
    after = {p.name: p.read_bytes() for p in checkpoints}
    assert before == after
    import pandas as pd

    rows = pd.read_parquet(tmp_path / "run/null_runs.parquet")
    assert len(rows) == 8 + 2 * 8 + 2 * 7
    assert len(rows.query("kind == 'U'")) == 16
    assert (tmp_path / "run/tendency_summary.md").is_file()
    assert (tmp_path / "run/plan03_representation_shortlist.json").is_file()
    assert all(np.isfinite(rows["inertia"]))
    gap = pd.read_csv(tmp_path / "run/gap_curve.csv")
    assert gap["gap"].notna().all()
    summary = pd.read_csv(tmp_path / "run/null_summary.csv")
    assert summary["n_valid"].eq(2).all()
    assert summary["real_max"].notna().all()


def test_production_execution_requires_resource_gate(tmp_path, monkeypatch):
    monkeypatch.setattr("instacart_mining.evaluation.plan02_runner.ROOT", tmp_path)
    path = make_toy(tmp_path / "input")
    data = json.loads(path.read_text())
    data["toy"] = False
    path.write_text(json.dumps(data))
    run = Experiment(path, tmp_path / "artifacts/compact/plan02/run")
    with pytest.raises(ValueError, match="resource"):
        run.pca()


def test_fit_checkpoint_survives_scoring_failure(tmp_path, monkeypatch):
    from instacart_mining.evaluation import plan02_pca

    path = make_toy(tmp_path / "input")
    run = Experiment(path, tmp_path / "run", toy=True)
    rep = run.reps["baseline"]
    original = plan02_pca.compare_partitions

    def fail(*args, **kwargs):
        raise RuntimeError("metric interruption")

    monkeypatch.setattr(plan02_pca, "compare_partitions", fail)
    with pytest.raises(RuntimeError, match="metric interruption"):
        run._fit("baseline", rep, 2, "pca")
    files = list((run.output / "checkpoints").glob("*_fit.json"))
    assert len(files) == 1
    before = files[0].read_bytes()
    monkeypatch.setattr(plan02_pca, "compare_partitions", original)
    result = run._fit("baseline", rep, 2, "pca")
    assert result["status"] == "complete"
    assert before == files[0].read_bytes()


def test_metric_only_changes_do_not_change_fit_key():
    geometry = {
        "fit_matrix_sha256": "fit",
        "matrix_sha256": "archive1",
        "eval_ids_sha256": "ids1",
        "pipeline": {"identity": True},
    }
    updated = dict(geometry, matrix_sha256="archive2", eval_ids_sha256="ids2")
    assert model_key(geometry, 2) == model_key(updated, 2)


def test_changed_input_prevents_resume_and_wrong_R0_rejected(tmp_path):
    path = make_toy(tmp_path / "input")
    run = Experiment(path, tmp_path / "run", toy=True)
    spec = json.loads(path.read_text())
    spec["resources"] = {"approved": False}
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="binding changed"):
        Experiment(path, run.output, toy=True)
    from style_experiment_io import checksum

    with np.load(path.parent / "native.npz") as archive:
        arrays = dict(archive)
    arrays["eval"] = arrays["eval"] * 2
    reference = path.parent / "reference.npz"
    np.savez_compressed(reference, **arrays)
    spec["references"]["R0"] = dict(path=reference.name, sha256=checksum(reference))
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="R0 must equal"):
        load_inputs(path)


def test_pilot_does_not_truncate_completed_core(tmp_path):
    path = make_toy(tmp_path / "input")
    run = Experiment(path, tmp_path / "run", toy=True)
    run.pca()
    registry = json.loads((run.output / "representation_registry.json").read_text())
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            dict(
                status="approved",
                registry_sha256=digest(registry),
                representations=["baseline"],
                rationale="toy ordering check",
            )
        )
    )
    run.lock(lock)
    run.pilot()
    run.nulls()
    before = (run.output / "null_runs.parquet").read_bytes()
    run.pilot()
    assert (run.output / "null_runs.parquet").read_bytes() == before


def test_locked_pca_geometry_reconstructs_exact_fit_matrix(tmp_path):
    from hashlib import sha256

    path = make_toy(tmp_path / "input")
    run = Experiment(path, tmp_path / "run", toy=True)
    run.pca()
    registry = json.loads((run.output / "representation_registry.json").read_text())
    child = next(r for r in registry["representations"] if r["origin"] == "PCA90")
    lock = tmp_path / "lock.json"
    lock.write_text(
        json.dumps(
            dict(
                status="approved",
                registry_sha256=digest(registry),
                representations=["baseline", child["id"]],
                rationale="toy exact PCA replay",
            )
        )
    )
    run.lock(lock)
    replayed = run._locked()[child["id"]]
    assert (
        sha256(replayed["data"]["fit"].tobytes()).hexdigest()
        == replayed["geometry"]["fit_matrix_sha256"]
    )
    assert (
        sha256(replayed["data"]["eval"].tobytes()).hexdigest()
        == replayed["geometry"]["eval_matrix_sha256"]
    )


def test_representation_history_context_must_match(tmp_path):
    from style_experiment_io import checksum

    path = make_toy(tmp_path / "input")
    spec = json.loads(path.read_text())
    with np.load(path.parent / "native.npz") as source:
        arrays = dict(source)
    arrays["eval_n_orders"] = arrays["eval_n_orders"] + 1
    arrays["fit"] = arrays["fit"] * 2
    target = path.parent / "other.npz"
    np.savez_compressed(target, **arrays)
    other = dict(
        spec["representations"][0],
        id="other",
        baseline=False,
        matrix=dict(path=target.name, sha256=checksum(target)),
    )
    spec["representations"].append(other)
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="history context"):
        load_inputs(path)


def test_single_h2_rejects_other_feature_contract(tmp_path):
    path = make_toy(tmp_path / "input")
    spec = json.loads(path.read_text())
    spec["representation_mode"] = "single_h2"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="ordered nine H2"):
        load_inputs(path)


def single_h2_fixture(tmp_path):
    """Create independent historical geometry with a different source signature."""
    from instacart_mining.evaluation.plan02_runner import H2_FEATURES
    from style_experiment_io import checksum

    path = make_toy(tmp_path / "input")
    spec = json.loads(path.read_text())
    native_path = path.parent / "native.npz"
    with np.load(native_path) as archive:
        data = dict(archive)
    historical = dict(data)
    historical_path = path.parent / "historical.npz"
    np.savez_compressed(historical_path, **historical)
    for scope in ("fit", "eval"):
        x = data[scope]
        data[scope] = np.column_stack([x, x * 0.1, x * 0.01])
    np.savez_compressed(native_path, **data)
    rep = spec["representations"][0]
    rep.update(id="H2", baseline=False, columns=H2_FEATURES)
    rep["matrix"]["sha256"] = checksum(native_path)
    rep["pipeline"]["weights"] = [1] * 9
    rep["pipeline"]["source_sha256"] = "h2-source"
    spec["representation_mode"] = "single_h2"
    spec["references"] = {
        name: dict(
            path=historical_path.name,
            sha256=checksum(historical_path),
            fit_ids_sha256=digest(data["fit_ids"].tolist()),
            eval_ids_sha256=digest(data["eval_ids"].tolist()),
            source_sha256="historical-source",
            rationale="Read-only historical geometry",
            pipeline=dict(source_sha256="historical-source"),
        )
        for name in ("R0", "R1")
    }
    path.write_text(json.dumps(spec))
    return path


def test_single_h2_independent_references_pca_lock_and_resume(tmp_path):
    path = single_h2_fixture(tmp_path)
    run = Experiment(path, tmp_path / "run", toy=True)
    refs = run._references(np.arange(10))
    assert refs["H2"].shape == (10, 9)
    assert refs["R0"].shape == (10, 3)
    run.pca()
    registry = json.loads((run.output / "representation_registry.json").read_text())
    variant = next(r["id"] for r in registry["representations"] if r["origin"] == "PCA90")
    selection = tmp_path / "selection.json"
    selection.write_text(
        json.dumps(
            dict(
                status="approved",
                registry_sha256=digest(registry),
                representations=[variant],
                rationale="Synthetic PCA-only lock test",
            )
        )
    )
    run.lock(selection)
    run.pilot()
    run.tendency()
    run.nulls()
    run.report()
    shortlist = json.loads((run.output / "plan03_representation_shortlist.json").read_text())
    assert shortlist["status"] == "complete"
    assert shortlist["representations"] == [variant]
    run.pca()
    run.lock(selection)


@pytest.mark.parametrize("field", ["fit_ids_sha256", "eval_ids_sha256", "source_sha256"])
def test_single_h2_reference_provenance_rejected(tmp_path, field):
    path = single_h2_fixture(tmp_path)
    spec = json.loads(path.read_text())
    spec["references"]["R0"][field] = "wrong"
    path.write_text(json.dumps(spec))
    with pytest.raises(ValueError):
        load_inputs(path)
