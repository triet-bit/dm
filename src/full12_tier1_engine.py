"""Validated inputs, checkpoint compatibility and representation workers for Tier 1."""

from __future__ import annotations

import inspect
import json
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

import run_full12_weighting_pilot as pilot
from full12_weighting_io import checksum, hash_ids, read_split, read_train_features
from full12_weighting_manifest import canonical_tier1_runs, pilot_run_ids
from instacart_mining.weighting.feature_spaces import FEATURE_GROUPS, FEATURES
from instacart_mining.weighting.truncated_history import create_inner_split, create_scoring_sample
from style_experiment_io import save_json

PILOT = Path("artifacts/full12_feature_weighting/pilot")
TIER1 = Path("artifacts/full12_feature_weighting/tier1")


def read_json(path: Path) -> dict:
    """Read one local strict JSON artifact."""
    return json.loads(path.read_text(encoding="utf-8"))


def digest(value: object) -> str:
    """Hash an ordered JSON-compatible protocol payload."""
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def protocol_hash(root: Path) -> str:
    """Fingerprint numerical code independently of pilot/report orchestration code."""
    functions = (
        pilot._run_one,
        pilot._silhouette_values,
        pilot._davies_bouldin,
        pilot._history_eta_squared,
        pilot._write_distance_matrix,
        pilot._write_run_checkpoint,
        pilot._load_run_checkpoint,
    )
    return digest(
        {
            "engine": checksum(Path(__file__)),
            "feature_spaces": checksum(root / "src/instacart_mining/weighting/feature_spaces.py"),
            "numerical_functions": [inspect.getsource(function) for function in functions],
        }
    )


def load_context(root: Path, verify_sources: bool = True) -> dict:
    """Validate frozen inputs and reconstruct the exact pilot canonical Tier1 matrix."""
    directory = root / PILOT
    preflight = read_json(directory / "preflight_manifest.json")
    prefix = read_json(directory / "truncated_history_manifest.json")
    if preflight["status"] != "complete" or prefix["status"] != "complete":
        raise ValueError("Preflight and prefix cache must be complete.")
    pilot._verify_output_hashes(directory, preflight)
    if verify_sources:
        for name, expected in preflight["source_hashes"].items():
            if checksum(root / name) != expected:
                raise ValueError(f"Source hash changed: {name}")
    for name, details in prefix["output"].items():
        if checksum(directory / name) != details["sha256"]:
            raise ValueError(f"Prefix output hash changed: {name}")
    versions = {name: version(name) for name in preflight["versions"]}
    if versions != preflight["versions"]:
        raise ValueError("Numerical dependency versions differ from the frozen inputs.")
    ids = {
        name: pd.Index(pd.read_csv(directory / file)["user_id"], name="user_id")
        for name, file in (
            ("fit", "inner_fit_ids.csv"),
            ("screen", "inner_screen_ids.csv"),
            ("sample", "inner_screen_sample_ids.csv"),
        )
    }
    official = read_split(root / "artifacts/customer_split.csv")
    expected_fit, expected_screen = create_inner_split(official.index[official.eq("train")])
    expected_sample = create_scoring_sample(expected_screen)
    for name, expected in zip(ids, (expected_fit, expected_screen, expected_sample), strict=True):
        if not ids[name].equals(expected):
            raise ValueError(f"Locked {name} membership or order changed.")
        key = f"{name}_ids_sha256"
        if hash_ids(ids[name]) != preflight[key]:
            raise ValueError(f"ID digest differs: {name}")
    matrices = {
        name: np.load(directory / file, mmap_mode="r", allow_pickle=False)
        for name, file in (
            ("fit", "inner_fit_full12.npy"),
            ("screen", "inner_screen_full12.npy"),
            ("sample", "inner_screen_sample_full12.npy"),
        )
    }
    for name, matrix in matrices.items():
        if (
            matrix.shape != (len(ids[name]), len(FEATURES))
            or matrix.dtype != np.float64
            or not np.isfinite(matrix).all()
        ):
            raise ValueError(f"Invalid {name} matrix shape, dtype or values.")
    positions = ids["screen"].get_indexer(ids["sample"])
    if not np.array_equal(matrices["sample"], matrices["screen"][positions]):
        raise ValueError("Scoring matrix is not the ordered subset of inner-screen.")
    train_ids = ids["fit"].append(ids["screen"])
    raw = read_train_features(root / "artifacts/customer_style_features.csv", train_ids)
    scaler = joblib.load(directory / "inner_scaler.joblib")
    from instacart_mining.weighting.feature_spaces import transform_raw_features

    transformed = transform_raw_features(raw)
    fit_values = transformed.loc[ids["fit"]].to_numpy()
    np.testing.assert_allclose(scaler.mean_, fit_values.mean(axis=0), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(scaler.var_, fit_values.var(axis=0), rtol=1e-12, atol=1e-12)
    for name in matrices:
        np.testing.assert_array_equal(
            matrices[name], scaler.transform(transformed.loc[ids[name]].to_numpy())
        )
    import tomllib

    config = tomllib.loads((root / "config/project.toml").read_text(encoding="utf-8"))
    runs, dedup = canonical_tier1_runs(
        checksum(directory / "inner_scaler.joblib"),
        preflight["fit_ids_sha256"],
        preflight["screen_ids_sha256"],
        preflight["sample_ids_sha256"],
        versions,
        config,
    )
    original = read_json(directory / "experiment_manifest.json")
    if [run["canonical_key"] for run in runs] != [
        run["canonical_key"] for run in original["tier1"]["runs"]
    ]:
        raise ValueError("Current canonical matrix differs from the pilot manifest.")
    inputs = {
        "preflight_manifest_sha256": checksum(directory / "preflight_manifest.json"),
        "prefix_manifest_sha256": checksum(directory / "truncated_history_manifest.json"),
        "source_hashes": preflight["source_hashes"],
        "versions": versions,
    }
    signature = {**inputs, "numerical_protocol_sha256": protocol_hash(root)}
    return {
        "root": root,
        "pilot": directory,
        "output": root / TIER1,
        "runs": runs,
        "dedup": dedup,
        "signature": signature,
        "inputs": inputs,
        "matrices": matrices,
        "ids": ids,
        "positions": positions,
        "config": config,
        "n_orders": raw.loc[ids["screen"], "n_orders"].to_numpy(dtype="float64"),
    }


def check_model(model: object, spec: dict, matrix: np.ndarray) -> None:
    """Reject estimator classes, fitted dimensions or parameters outside a canonical run."""
    expected_class = KMeans if spec["algorithm"] == "KMeans" else GaussianMixture
    if type(model) is not expected_class or model.n_features_in_ != len(spec["features"]):
        raise ValueError("Checkpoint estimator type or fitted dimension differs.")
    expected = {**spec["model_params"], "random_state": spec["seed"]}
    expected["n_clusters" if spec["algorithm"] == "KMeans" else "n_components"] = spec["k"]
    if spec["algorithm"] == "GMM":
        expected["covariance_type"] = spec["covariance_type"]
    for name, value in expected.items():
        if model.get_params()[name] != value:
            raise ValueError(f"Checkpoint estimator parameter differs: {name}")
    if matrix.shape[1] != model.n_features_in_:
        raise ValueError("Checkpoint prediction matrix dimension differs.")


def represented(matrices: dict, spec: dict) -> tuple[np.ndarray, ...]:
    """Create weighted views once per representation from frozen, already scaled inputs."""
    indices = [FEATURES.index(name) for name in spec["features"]]
    weights = np.asarray([spec["weights"][name] for name in spec["features"]])
    return tuple(
        np.ascontiguousarray(matrices[name][:, indices] * weights)
        for name in ("fit", "screen", "sample")
    )


def validate_pilot(context: dict) -> dict:
    """Audit all ten legacy artifacts using canonical inputs, parameters and predictions."""
    records = {}
    targets = set(pilot_run_ids(context["runs"]))
    from sklearn.metrics import pairwise_distances

    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(limits=1, user_api="blas"))
        stack.enter_context(threadpool_limits(4, user_api="openmp"))
        references = open_references(context, stack)
        for spec in context["runs"]:
            if spec["canonical_key_sha256"] not in targets:
                continue
            directory = context["pilot"] / "runs" / spec["run_id"]
            checkpoint = read_json(directory / "checkpoint.json")
            signature = checkpoint["signature"]
            if {key: signature.get(key) for key in context["inputs"]} != context["inputs"]:
                raise ValueError(f"Legacy inputs differ: {spec['run_id']}")
            metrics = pilot._load_run_checkpoint(directory, spec, signature)
            for key in (
                "features",
                "weights",
                "algorithm",
                "k",
                "covariance_type",
                "seed",
                "model_params",
                "canonical_key_sha256",
            ):
                if metrics[key] != spec[key]:
                    raise ValueError(f"Legacy metric configuration differs: {key}")
            if not metrics["converged"]:
                raise ValueError("Nonconverged pilot cannot be counted as completed.")
            labels = np.load(directory / "labels.npy", allow_pickle=False)
            matrix = represented(context["matrices"], spec)[1]
            model = joblib.load(directory / "model.joblib")
            check_model(model, spec, matrix)
            np.testing.assert_array_equal(model.predict(matrix), labels)
            if (
                len(labels) != len(context["ids"]["screen"])
                or metrics["n_fit_users"] != len(context["ids"]["fit"])
                or metrics["n_scored_users"] != len(context["ids"]["sample"])
            ):
                raise ValueError("Pilot checkpoint cohort counts differ.")
            sample = matrix[context["positions"]]
            sample_labels = labels[context["positions"]]
            distances = pairwise_distances(sample, metric="euclidean", n_jobs=1)
            np.fill_diagonal(distances, 0)
            for name, distance in (
                ("native", distances),
                ("scoring_R0", references["R0"]["distance"]),
                ("scoring_R1", references["R1"]["distance"]),
            ):
                recomputed = pilot._silhouette_values(distance, sample_labels)
                for metric, value in recomputed.items():
                    if value is None:
                        if metrics[name][metric] is not None:
                            raise ValueError("Pilot metric definition changed.")
                    else:
                        np.testing.assert_allclose(
                            metrics[name][metric], value, rtol=1e-10, atol=1e-12
                        )
            for name, values in (
                ("native", sample),
                ("R0", references["R0"]["sample_matrix"]),
                ("R1", references["R1"]["sample_matrix"]),
            ):
                np.testing.assert_allclose(
                    metrics[f"DBI_{name}"],
                    pilot._davies_bouldin(values, sample_labels),
                    rtol=1e-10,
                    atol=1e-12,
                )
            del distances
            records[spec["run_id"]] = {
                "canonical_key_sha256": spec["canonical_key_sha256"],
                "checkpoint_sha256": checksum(directory / "checkpoint.json"),
                "producer_signature": signature,
                "payload_hashes_verified": True,
                "parameters_verified": True,
                "all_inner_screen_predictions_equal": True,
                "native_R0_R1_silhouette_and_DBI_recomputed_equal": True,
            }
    if len(records) != 10:
        raise ValueError("Exactly ten canonical pilot artifacts are required.")
    return {
        "status": "compatible",
        "consumer_signature": context["signature"],
        "policy": (
            "explicit canonical/input/estimator/prediction validation; producer hash preserved"
        ),
        "runs": records,
    }


def load_completed(context: dict, spec: dict, audit: dict) -> tuple[dict, np.ndarray] | None:
    """Load a compatible pilot artifact or a strictly matching new Tier1 checkpoint."""
    if audit["consumer_signature"] != context["signature"]:
        raise ValueError("Compatibility audit is stale for current numerical code or inputs.")
    entry = audit["runs"].get(spec["run_id"])
    if entry:
        directory = context["pilot"] / "runs" / spec["run_id"]
        if checksum(directory / "checkpoint.json") != entry["checkpoint_sha256"]:
            raise ValueError("Pilot checkpoint changed after compatibility audit.")
        signature = entry["producer_signature"]
    else:
        directory = context["output"] / "runs" / spec["run_id"]
        signature = context["signature"]
    row = pilot._load_run_checkpoint(directory, spec, signature)
    if row is None:
        return None
    if not row["converged"]:
        raise ValueError(f"Nonconverged run needs an explicit decision: {spec['run_id']}")
    return row, np.load(directory / "labels.npy", allow_pickle=False)


def representation_schedule(runs: list[dict]) -> list[list[dict]]:
    """Group every k/covariance by representation, with Full12 W0 and full groups first."""
    groups: dict[str, list[dict]] = {}
    for spec in runs:
        groups.setdefault(spec["feature_set_id"], []).append(spec)

    def priority(specs: list[dict]) -> tuple:
        spec = specs[0]
        features = tuple(spec["features"])
        first = features == FEATURES and spec["alpha"] == 0
        full_group = features in FEATURE_GROUPS.values()
        return (not first, not full_group, spec["feature_set_id"])

    return [
        sorted(specs, key=lambda s: (s["algorithm"] != "KMeans", s["k"], str(s["covariance_type"])))
        for specs in sorted(groups.values(), key=priority)
    ]


def open_references(context: dict, stack: ExitStack) -> dict:
    """Open already verified fixed reference matrices and register mmap cleanup."""
    directory = context["pilot"] / pilot.DISTANCE_DIR
    manifest = read_json(directory / "references_manifest.json")
    if manifest["sample_ids_sha256"] != hash_ids(context["ids"]["sample"]):
        raise ValueError("Reference sample IDs differ.")
    if manifest["scaler_sha256"] != checksum(context["pilot"] / "inner_scaler.joblib"):
        raise ValueError("Reference scaler differs.")
    references = {"score_positions": context["positions"]}
    for name, details in manifest["references"].items():
        path = directory / details["file"]
        if checksum(path) != details["sha256"]:
            raise ValueError(f"Fixed reference hash changed: {name}")
        matrix = np.load(path, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(context["ids"]["sample"]),) * 2 or matrix.dtype != np.float64:
            raise ValueError("Reference matrix shape/dtype differs.")
        stack.callback(matrix._mmap.close)
        weights = np.asarray([details["weights"][f] for f in FEATURES])
        references[name] = {
            "distance": matrix,
            "path": path,
            "sample_matrix": context["matrices"]["sample"] * weights,
        }
    return references


def execute_representation(context: dict, specs: list[dict], audit: dict) -> dict:
    """Resume complete runs and build one native distance cache for remaining k values."""
    geometry = {
        digest({"features": spec["features"], "weights": spec["weights"]}) for spec in specs
    }
    if len(geometry) != 1:
        raise ValueError("A worker must receive exactly one feature representation.")
    rows = []
    missing = []
    for spec in specs:
        saved = load_completed(context, spec, audit)
        if saved is None:
            missing.append(spec)
        else:
            rows.append(saved[0])
    if not missing:
        return {"reused": len(rows), "fitted": 0, "native_distance_builds": 0}
    directory = context["output"]
    (directory / pilot.DISTANCE_DIR).mkdir(parents=True, exist_ok=True)
    baseline_specs = {
        spec["k"]: spec
        for spec in context["runs"]
        if spec["algorithm"] == "KMeans"
        and tuple(spec["features"]) == FEATURES
        and spec["alpha"] == 0
    }
    tracker = {"max_active_bytes": 0}
    builds = 0
    build_seconds = 0.0
    started = perf_counter()
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(1, user_api="blas"))
        stack.enter_context(threadpool_limits(4, user_api="openmp"))
        references = open_references(context, stack)
        views = represented(context["matrices"], missing[0])
        references["represented_matrices"] = views
        spec0 = missing[0]
        fixed = tuple(spec0["features"]) == FEATURES and spec0["alpha"] in (0, 1)
        reference_bytes = sum(
            value["path"].stat().st_size for key, value in references.items() if key in ("R0", "R1")
        )
        if not fixed:
            temporary = stack.enter_context(
                TemporaryDirectory(prefix="native-", dir=directory / pilot.DISTANCE_DIR)
            )
            native_path = Path(temporary) / "distance.npy"
            required = reference_bytes + len(views[2]) ** 2 * 8 + 128
            if required > 2 * 1024**3:
                raise MemoryError("Active distance cache would exceed 2 GiB.")
            build_seconds = pilot._write_distance_matrix(native_path, views[2])
            native = np.load(native_path, mmap_mode="r", allow_pickle=False)
            stack.callback(native._mmap.close)
            references["native_override"] = {
                "path": native_path,
                "distance": native,
                "sha256": checksum(native_path),
            }
            builds = 1
            tracker["max_active_bytes"] = reference_bytes + native_path.stat().st_size
        else:
            tracker["max_active_bytes"] = reference_bytes
        for spec in missing:
            try:
                baseline = load_completed(context, baseline_specs[spec["k"]], audit)
                is_baseline = spec["run_id"] == baseline_specs[spec["k"]]["run_id"]
                if baseline is None and not is_baseline:
                    raise ValueError("Same-k Full12 W0 baseline must execute before this run.")
                settings = {
                    "kmeans": spec["model_params"] if spec["algorithm"] == "KMeans" else None,
                    "gmm": spec["model_params"] if spec["algorithm"] == "GMM" else None,
                }
                row, _ = pilot._run_one(
                    spec,
                    settings,
                    context["matrices"]["fit"],
                    context["matrices"]["screen"],
                    context["matrices"]["sample"],
                    references,
                    context["n_orders"],
                    None if baseline is None else baseline[1],
                    directory,
                    context["signature"],
                    tracker,
                )
                if not row["converged"]:
                    raise ValueError("Model did not converge; checkpoint retained, batch stopped.")
            except Exception as error:
                failure = directory / "runs" / spec["run_id"]
                failure.mkdir(parents=True, exist_ok=True)
                save_json(
                    failure / "failure.json",
                    {
                        "status": "failed",
                        "canonical_key_sha256": spec["canonical_key_sha256"],
                        "error_type": type(error).__name__,
                        "error": str(error),
                    },
                )
                raise
    return {
        "reused": len(rows),
        "fitted": len(missing),
        "native_distance_builds": builds,
        "native_distance_creation_seconds": build_seconds,
        "representation_elapsed_seconds": perf_counter() - started,
        "peak_distance_cache_bytes": tracker["max_active_bytes"],
    }
