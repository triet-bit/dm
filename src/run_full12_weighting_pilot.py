"""Run only the predeclared, checkpointed Full12 feature-weighting pilot."""

from __future__ import annotations

import argparse
import gc
import json
import os
import threading
import tomllib
import warnings
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    davies_bouldin_score,
    silhouette_samples,
)
from sklearn.mixture import GaussianMixture

from full12_weighting_io import checksum, hash_ids, read_train_features
from full12_weighting_manifest import canonical_tier1_runs, pilot_run_ids, tier2_budget_template
from instacart_mining.weighting.feature_spaces import (
    FEATURE_GROUPS,
    FEATURES,
    group_weights,
)
from style_experiment_io import code_checksum, save_json

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = Path("artifacts/full12_feature_weighting/pilot")
DISTANCE_DIR = "distance_cache"
RUN_FILES = {"model.joblib", "labels.npy", "metrics.json"}
K_VALUES = tuple(range(2, 9))


class ProcessTreePeak:
    """Sample aggregate RSS for the current Linux process and any child processes."""

    def __init__(self, root_pid: int | None = None, interval_seconds: float = 0.25) -> None:
        self.root_pid = root_pid or os.getpid()
        self.interval_seconds = interval_seconds
        self.peak_rss_bytes = 0
        self.peak_process_count = 0
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        """Start sampling without adding a third-party process monitor dependency."""
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    def stop(self) -> dict[str, int | float]:
        """Stop sampling and return the recorded process-tree peak."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)
        self._sample()
        return {
            "peak_process_tree_rss_bytes": self.peak_rss_bytes,
            "peak_process_tree_rss_gib": self.peak_rss_bytes / (1024**3),
            "peak_process_count": self.peak_process_count,
            "sampling_interval_seconds": self.interval_seconds,
        }

    def _sample_loop(self) -> None:
        while not self._stop.wait(self.interval_seconds):
            self._sample()

    def _sample(self) -> None:
        """Read /proc status records and sum RSS over current descendants."""
        parents: dict[int, int] = {}
        rss: dict[int, int] = {}
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                pid = int(entry.name)
                parent = 0
                memory = 0
                for line in (entry / "status").read_text(encoding="utf-8").splitlines():
                    if line.startswith("PPid:"):
                        parent = int(line.split()[1])
                    elif line.startswith("VmRSS:"):
                        memory = int(line.split()[1]) * 1024
                parents[pid] = parent
                rss[pid] = memory
            except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError):
                continue
        descendants = {self.root_pid}
        changed = True
        while changed:
            old_size = len(descendants)
            descendants.update(pid for pid, parent in parents.items() if parent in descendants)
            changed = len(descendants) != old_size
        self.peak_process_count = max(self.peak_process_count, len(descendants))
        self.peak_rss_bytes = max(
            self.peak_rss_bytes, sum(rss.get(pid, 0) for pid in descendants)
        )


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _verify_output_hashes(directory: Path, manifest: dict) -> None:
    """Reject stale or corrupted preprocessing and reliability artifacts."""
    for name, digest in manifest.get("outputs", {}).items():
        path = directory / name
        if not path.is_file() or checksum(path) != digest:
            raise ValueError(f"Preflight output hash mismatch: {path}")


def _system_memory() -> dict[str, int | float]:
    """Return Linux total and currently available memory from /proc/meminfo."""
    values = {}
    for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            name, amount, _ = line.split()
            values[name.rstrip(":")] = int(amount) * 1024
    if "MemTotal" not in values or "MemAvailable" not in values:
        raise RuntimeError("System memory information is unavailable.")
    values["MemTotal_gib"] = values["MemTotal"] / (1024**3)
    values["MemAvailable_gib"] = values["MemAvailable"] / (1024**3)
    return values


def _write_distance_matrix(path: Path, values: np.ndarray, block_rows: int = 256) -> float:
    """Write float64 Euclidean distances by row blocks to a single mmap cache."""
    from numpy.lib.format import open_memmap
    from sklearn.metrics import pairwise_distances

    if values.dtype != np.float64 or values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Distance source representation must be a finite float64 matrix.")
    path.parent.mkdir(parents=True, exist_ok=True)
    started = perf_counter()
    distance = open_memmap(path, mode="w+", dtype="float64", shape=(len(values), len(values)))
    for start in range(0, len(values), block_rows):
        stop = min(start + block_rows, len(values))
        distance[start:stop] = pairwise_distances(
            values[start:stop], values, metric="euclidean", n_jobs=1
        )
    np.fill_diagonal(distance, 0.0)
    distance.flush()
    del distance
    return perf_counter() - started


def _ensure_fixed_references(
    output: Path,
    sample_matrix: np.ndarray,
    sample_ids_hash: str,
    scaler_hash: str,
) -> dict:
    """Create or verify fixed R0/R1 Full12 references under the 2 GiB cache ceiling."""
    distance_dir = output / DISTANCE_DIR
    distance_dir.mkdir(parents=True, exist_ok=True)
    references = {
        "R0": {
            "file": "reference_R0_full12_W0.npy",
            "weights": group_weights(FEATURES, alpha=0, policy="rebalanced"),
            "alpha": 0.0,
        },
        "R1": {
            "file": "reference_R1_full12_W4.npy",
            "weights": group_weights(FEATURES, alpha=1, policy="rebalanced"),
            "alpha": 1.0,
        },
    }
    meta_path = distance_dir / "references_manifest.json"
    if meta_path.exists():
        previous = _read_json(meta_path)
        if previous.get("sample_ids_sha256") != sample_ids_hash or previous.get(
            "scaler_sha256"
        ) != scaler_hash:
            raise ValueError("Fixed reference cache belongs to a different inner split or scaler.")
        for name, details in references.items():
            file_name = details["file"]
            path = distance_dir / file_name
            if not path.is_file() or checksum(path) != previous["references"][name]["sha256"]:
                raise ValueError(f"Fixed reference distance cache is missing or corrupt: {path}")
        return previous

    created = {}
    for name, details in references.items():
        vector = np.array(
            [details["weights"][feature] for feature in FEATURES], dtype="float64"
        )
        represented = np.ascontiguousarray(sample_matrix * vector)
        path = distance_dir / details["file"]
        seconds = _write_distance_matrix(path, represented)
        created[name] = {
            "file": details["file"],
            "bytes": path.stat().st_size,
            "sha256": checksum(path),
            "alpha": details["alpha"],
            "weights": details["weights"],
            "distance_metric": "euclidean",
            "dtype": "float64",
            "shape": [len(sample_matrix), len(sample_matrix)],
            "creation_seconds": seconds,
        }
    manifest = {
        "status": "complete",
        "sample_ids_sha256": sample_ids_hash,
        "scaler_sha256": scaler_hash,
        "sample_size": len(sample_matrix),
        "references": created,
    }
    save_json(meta_path, manifest)
    return manifest


def _silhouette_values(distance: np.ndarray, labels: np.ndarray) -> dict:
    """Return explicit Silhouette summaries or an undefined reason for a bad partition."""
    unique = np.unique(labels)
    if not 1 < len(unique) < len(labels):
        return {
            "silhouette_mean": None,
            "silhouette_median": None,
            "silhouette_negative_fraction": None,
            "undefined_reason": "requires at least2 labels and fewer labels than rows",
        }
    scores = silhouette_samples(distance, labels, metric="precomputed")
    return {
        "silhouette_mean": float(scores.mean()),
        "silhouette_median": float(np.median(scores)),
        "silhouette_negative_fraction": float(np.mean(scores < 0)),
        "undefined_reason": None,
    }


def _davies_bouldin(values: np.ndarray, labels: np.ndarray) -> float | None:
    """Return DBI or undefined when a partition has an invalid cluster count."""
    if not 1 < len(np.unique(labels)) < len(labels):
        return None
    return float(davies_bouldin_score(values, labels))


def _history_eta_squared(n_orders: np.ndarray, labels: np.ndarray) -> float:
    """Compute descriptive eta-squared for log1p prior order count."""
    values = np.log1p(n_orders.astype("float64"))
    total = float(np.square(values - values.mean()).sum())
    if total == 0:
        return 0.0
    between = sum(
        np.sum(labels == label) * (values[labels == label].mean() - values.mean()) ** 2
        for label in np.unique(labels)
    )
    return float(between / total)


def _write_run_checkpoint(
    run_dir: Path,
    spec: dict,
    signature: dict,
    model: Any,
    labels: np.ndarray,
    row: dict,
) -> float:
    """Publish model, full predictions and metrics before the completion marker."""
    started = perf_counter()
    run_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="checkpoint-", dir=run_dir) as temp_name:
        temporary = Path(temp_name)
        joblib.dump(model, temporary / "model.joblib")
        np.save(temporary / "labels.npy", labels, allow_pickle=False)
        save_json(temporary / "metrics.json", row)
        outputs = {name: checksum(temporary / name) for name in sorted(RUN_FILES)}
        for name in RUN_FILES:
            (temporary / name).replace(run_dir / name)
    save_json(
        run_dir / "checkpoint.json",
        {
            "status": "complete",
            "canonical_key_sha256": spec["canonical_key_sha256"],
            "signature": signature,
            "outputs": outputs,
        },
    )
    return perf_counter() - started


def _load_run_checkpoint(run_dir: Path, spec: dict, signature: dict) -> dict | None:
    """Reuse a pilot model only when its canonical inputs and all payload hashes match."""
    checkpoint_path = run_dir / "checkpoint.json"
    if not checkpoint_path.exists():
        return None
    checkpoint = _read_json(checkpoint_path)
    if (
        checkpoint.get("status") != "complete"
        or checkpoint.get("canonical_key_sha256") != spec["canonical_key_sha256"]
        or checkpoint.get("signature") != signature
        or set(checkpoint.get("outputs", {})) != RUN_FILES
    ):
        raise ValueError(f"Pilot checkpoint signature differs: {run_dir}")
    for name, digest in checkpoint["outputs"].items():
        if checksum(run_dir / name) != digest:
            raise ValueError(f"Pilot checkpoint output hash differs: {run_dir / name}")
    return _read_json(run_dir / "metrics.json")


def _run_one(
    spec: dict,
    settings: dict,
    fit_matrix: np.ndarray,
    screen_matrix: np.ndarray,
    sample_matrix: np.ndarray,
    references: dict,
    n_orders: np.ndarray,
    baseline_labels: np.ndarray | None,
    output: Path,
    signature: dict,
    distance_cache_tracker: dict,
) -> tuple[dict, np.ndarray]:
    """Fit one canonical run, predict inner-screen, score three spaces and checkpoint."""
    run_dir = output / "runs" / spec["run_id"]
    saved = _load_run_checkpoint(run_dir, spec, signature)
    if saved is not None:
        labels = np.load(run_dir / "labels.npy", allow_pickle=False)
        return saved, labels

    feature_positions = [FEATURES.index(name) for name in spec["features"]]
    weights = np.asarray([spec["weights"][name] for name in spec["features"]], dtype="float64")
    represented = references.get("represented_matrices")
    if represented is None:
        x_fit = np.ascontiguousarray(fit_matrix[:, feature_positions] * weights)
        x_screen = np.ascontiguousarray(screen_matrix[:, feature_positions] * weights)
        x_sample = np.ascontiguousarray(sample_matrix[:, feature_positions] * weights)
    else:
        x_fit, x_screen, x_sample = represented
    if x_fit.dtype != np.float64 or not np.isfinite(x_fit).all():
        raise ValueError("Pilot model input must be finite float64 with no second scaling.")

    warnings_seen: list[str] = []
    model_start = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if spec["algorithm"] == "KMeans":
            model = KMeans(
                n_clusters=spec["k"],
                random_state=spec["seed"],
                **settings["kmeans"],
            )
        else:
            model = GaussianMixture(
                n_components=spec["k"],
                covariance_type=spec["covariance_type"],
                random_state=spec["seed"],
                **settings["gmm"],
            )
        model.fit(x_fit)
        fit_seconds = perf_counter() - model_start
        predict_start = perf_counter()
        labels = model.predict(x_screen)
        predict_seconds = perf_counter() - predict_start
        warnings_seen = [str(item.message) for item in caught]

    posterior = None
    posterior_seconds = 0.0
    gmm_score_seconds = 0.0
    if spec["algorithm"] == "GMM":
        posterior_start = perf_counter()
        posterior = model.predict_proba(x_screen)
        posterior_seconds = perf_counter() - posterior_start
        gmm_score_start = perf_counter()
        bic_train = float(model.bic(x_fit))
        aic_train = float(model.aic(x_fit))
        mean_log_likelihood_screen = float(model.score(x_screen))
        gmm_score_seconds = perf_counter() - gmm_score_start
    else:
        bic_train = aic_train = mean_log_likelihood_screen = None

    counts = np.bincount(labels, minlength=spec["k"])
    row: dict[str, Any] = {
        "run_id": spec["run_id"],
        "canonical_key_sha256": spec["canonical_key_sha256"],
        "stage": spec["stage"],
        "label": spec["label"],
        "feature_set_id": spec["feature_set_id"],
        "features": spec["features"],
        "feature_count": spec["feature_count"],
        "groups_present": spec["groups_present"],
        "algorithm": spec["algorithm"],
        "k": spec["k"],
        "covariance_type": spec["covariance_type"],
        "alpha": spec["alpha"],
        "weight_policy": spec["weight_policy"],
        "weights": spec["weights"],
        "seed": spec["seed"],
        "model_params": spec["model_params"],
        "n_fit_users": len(x_fit),
        "n_predicted_users": len(x_screen),
        "n_scored_users": len(sample_matrix),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
        "posterior_seconds": posterior_seconds,
        "gmm_score_seconds": gmm_score_seconds,
        "warnings": warnings_seen,
        "converged": (
            bool(model.converged_)
            if spec["algorithm"] == "GMM"
            else bool(model.n_iter_ < settings["kmeans"]["max_iter"])
        ),
        "iteration_limit_reached": bool(model.n_iter_ >= model.max_iter),
        "status": "complete",
        "n_iter": int(model.n_iter_),
        "cluster_counts_inner_screen": counts.tolist(),
        "min_cluster_pct_inner_screen": float(100 * counts.min() / len(labels)),
        "history_eta_squared_log1p_n_orders": _history_eta_squared(n_orders, labels),
        "bic_inner_fit": bic_train,
        "aic_inner_fit": aic_train,
        "mean_log_likelihood_inner_screen": mean_log_likelihood_screen,
    }
    if posterior is not None:
        max_probability = posterior.max(axis=1)
        safe_posterior = np.clip(posterior, 1e-300, 1)
        entropy = -np.sum(safe_posterior * np.log(safe_posterior), axis=1)
        row["posterior_max_probability_mean"] = float(max_probability.mean())
        row["posterior_entropy_mean"] = float(entropy.mean())
    else:
        row["posterior_max_probability_mean"] = None
        row["posterior_entropy_mean"] = None

    native_is_r0 = spec["features"] == list(FEATURES) and spec["alpha"] == 0.0
    native_is_r1 = spec["features"] == list(FEATURES) and spec["alpha"] == 1.0
    native_path = None
    native_creation_seconds = 0.0
    native_context = None
    native_override = references.get("native_override")
    if native_override is not None:
        native_path = native_override["path"]
        native_x = x_sample
    elif native_is_r0:
        native_path = references["R0"]["path"]
        native_x = references["R0"]["sample_matrix"]
    elif native_is_r1:
        native_path = references["R1"]["path"]
        native_x = references["R1"]["sample_matrix"]
    else:
        native_context = TemporaryDirectory(
            prefix="native-distance-", dir=output / DISTANCE_DIR
        )
        native_path = Path(native_context.name) / f"native_{spec['feature_set_id']}.npy"
        native_creation_seconds = _write_distance_matrix(native_path, x_sample)
        distance_cache_tracker["max_active_bytes"] = max(
            distance_cache_tracker["max_active_bytes"],
            sum(path.stat().st_size for path in (output / DISTANCE_DIR).glob("reference_*.npy"))
            + native_path.stat().st_size,
        )
        native_x = x_sample

    score_start = perf_counter()
    screen_positions = references["score_positions"]
    if native_override is not None:
        native_distance = native_override["distance"]
    elif native_is_r0:
        native_distance = references["R0"]["distance"]
        native_x = references["R0"]["sample_matrix"]
    elif native_is_r1:
        native_distance = references["R1"]["distance"]
        native_x = references["R1"]["sample_matrix"]
    else:
        native_distance = np.load(native_path, mmap_mode="r", allow_pickle=False)
    scored_labels = labels[screen_positions]
    row["native"] = _silhouette_values(native_distance, scored_labels)
    row["scoring_R0"] = _silhouette_values(references["R0"]["distance"], scored_labels)
    row["scoring_R1"] = _silhouette_values(references["R1"]["distance"], scored_labels)
    row["DBI_native"] = _davies_bouldin(native_x, scored_labels)
    row["DBI_R0"] = _davies_bouldin(references["R0"]["sample_matrix"], scored_labels)
    row["DBI_R1"] = _davies_bouldin(references["R1"]["sample_matrix"], scored_labels)
    row["ARI_to_Full12_KMeans_W0"] = (
        float(adjusted_rand_score(baseline_labels, labels))
        if baseline_labels is not None
        else None
    )
    row["scoring_seconds"] = perf_counter() - score_start + gmm_score_seconds
    row["distance_cache_creation_seconds"] = native_creation_seconds
    row["distance_cache_native_bytes"] = (
        0 if native_is_r0 or native_is_r1 else native_path.stat().st_size
    )
    row["distance_cache_native_sha256"] = (
        native_override["sha256"]
        if native_override is not None
        else checksum(native_path) if not (native_is_r0 or native_is_r1) else None
    )
    if native_override is None and not (native_is_r0 or native_is_r1):
        del native_distance
        gc.collect()
    if native_context is not None:
        native_context.cleanup()
    row["checkpoint_io_seconds"] = _write_run_checkpoint(
        run_dir, spec, signature, model, labels, row
    )
    # Refresh only the small metrics/marker payload after measuring checkpoint publication.
    save_json(run_dir / "metrics.json", row)
    checkpoint_path = run_dir / "checkpoint.json"
    checkpoint = _read_json(checkpoint_path)
    checkpoint["outputs"]["metrics.json"] = checksum(run_dir / "metrics.json")
    save_json(checkpoint_path, checkpoint)
    return row, labels


def _fit_spec(config: dict, spec: dict) -> dict:
    """Return the exact sklearn constructor parameters used by one canonical fit."""
    if spec["algorithm"] == "KMeans":
        km = config["clustering"]["kmeans"]
        return {
            "n_init": km["n_init"],
            "init": "k-means++",
            "algorithm": "lloyd",
            "max_iter": 300,
            "tol": 1e-4,
        }
    gmm = config["clustering"]["gmm"]
    return {
        "n_init": gmm["n_init"],
        "init_params": "kmeans",
        "max_iter": gmm["max_iter"],
        "tol": gmm["tol"],
        "reg_covar": gmm["reg_covar"],
    }


def run_pilot(root: Path = ROOT) -> dict:
    """Run and checkpoint only ten predeclared canonical Tier1 k3 pilot fits."""
    started = perf_counter()
    monitor = ProcessTreePeak()
    monitor.start()
    output = root / ARTIFACT_DIR
    preflight = _read_json(output / "preflight_manifest.json")
    prefix_manifest = _read_json(output / "truncated_history_manifest.json")
    _verify_output_hashes(output, preflight)
    for name, detail in prefix_manifest["output"].items():
        path = output / name
        if not path.is_file() or checksum(path) != detail["sha256"]:
            raise ValueError(f"Prefix cache output hash mismatch: {path}")
    config = tomllib.loads((root / "config/project.toml").read_text(encoding="utf-8"))

    fit_ids = pd.Index(
        pd.read_csv(output / "inner_fit_ids.csv", dtype={"user_id": "int32"})["user_id"],
        name="user_id",
    )
    screen_ids = pd.Index(
        pd.read_csv(output / "inner_screen_ids.csv", dtype={"user_id": "int32"})["user_id"],
        name="user_id",
    )
    sample_ids = pd.Index(
        pd.read_csv(output / "inner_screen_sample_ids.csv", dtype={"user_id": "int32"})[
            "user_id"
        ],
        name="user_id",
    )
    fit_matrix = np.load(output / "inner_fit_full12.npy", allow_pickle=False)
    screen_matrix = np.load(output / "inner_screen_full12.npy", allow_pickle=False)
    sample_matrix = np.load(output / "inner_screen_sample_full12.npy", allow_pickle=False)
    if (
        fit_matrix.shape != (len(fit_ids), len(FEATURES))
        or screen_matrix.shape != (len(screen_ids), len(FEATURES))
        or sample_matrix.shape != (len(sample_ids), len(FEATURES))
        or any(matrix.dtype != np.float64 or not np.isfinite(matrix).all() for matrix in (
            fit_matrix,
            screen_matrix,
            sample_matrix,
        ))
    ):
        raise ValueError("Inner split matrices have invalid shape, dtype or values.")
    if len(fit_ids) != 115476 or len(screen_ids) != 28870 or len(sample_ids) != 5000:
        raise ValueError("Inner split or scoring sample count differs from locked preflight.")
    positions = screen_ids.get_indexer(sample_ids)
    if (positions < 0).any() or not sample_ids.is_unique:
        raise ValueError("Every scoring ID must be present once in inner-screen.")
    sample_hash = hash_ids(sample_ids)
    if sample_hash != preflight["sample_ids_sha256"]:
        raise ValueError("Scoring sample IDs changed after preflight.")

    train_ids = pd.Index(np.concatenate([fit_ids.to_numpy(), screen_ids.to_numpy()]))
    train = read_train_features(root / "artifacts/customer_style_features.csv", train_ids)
    n_orders = train.loc[screen_ids, "n_orders"].to_numpy(dtype="float64")
    scaler_hash = checksum(output / "inner_scaler.joblib")
    versions = {
        name: version(name) for name in ("numpy", "pandas", "scikit-learn", "pyarrow", "joblib")
    }
    code_paths = [
        Path(__file__),
        root / "src/full12_weighting_manifest.py",
        root / "src/full12_weighting_io.py",
        root / "src/prepare_full12_weighting_inputs.py",
        root / "src/style_experiment_io.py",
        root / "src/instacart_mining/weighting/feature_spaces.py",
        root / "src/instacart_mining/weighting/truncated_history.py",
    ]
    code_hash = code_checksum(code_paths)
    runs, dedup = canonical_tier1_runs(
        scaler_hash,
        preflight["fit_ids_sha256"],
        preflight["screen_ids_sha256"],
        sample_hash,
        versions,
        config,
    )
    selected_ids = pilot_run_ids(runs)
    by_id = {row["canonical_key_sha256"]: row for row in runs}
    pilot_specs = [by_id[key] for key in selected_ids]
    model_signature = {
        "preflight_manifest_sha256": checksum(output / "preflight_manifest.json"),
        "prefix_manifest_sha256": checksum(output / "truncated_history_manifest.json"),
        "source_hashes": preflight["source_hashes"],
        "code_hash": code_hash,
        "versions": versions,
    }
    existing_style = _read_json(root / "artifacts/style_clustering/prepared/manifest.json")
    old_reuse = {
        "style37_fits_available": 37,
        "compatible_inner_fits_reused": 0,
        "reason": "legacy matrices were scaled on all official train IDs, not inner_fit IDs",
        "raw_feature_table_reused": True,
        "order_level_cache_reused": True,
        "legacy_fit_split": existing_style.get("fit_split"),
        "legacy_test_evaluated": existing_style.get("test_evaluated"),
    }
    manifest = {
        "status": "pilot_running",
        "official_baseline": "Full12_W0",
        "test_evaluated": False,
        "feature_groups": {name: list(cols) for name, cols in FEATURE_GROUPS.items()},
        "inner_protocol": {
            "official_train_users": 144346,
            "inner_fit_users": len(fit_ids),
            "inner_screen_users": len(screen_ids),
            "scoring_sample_users": len(sample_ids),
            "seed": 42,
            "fit_ids_sha256": preflight["fit_ids_sha256"],
            "screen_ids_sha256": preflight["screen_ids_sha256"],
            "scoring_sample_ids_sha256": sample_hash,
            "scaler_fit_scope": "inner_fit only",
            "numeric_dtype": "float64",
        },
        "source_hashes": preflight["source_hashes"],
        "versions": versions,
        "code_hash": code_hash,
        "tier1": {
            "nominal_unique_fit_count": 760,
            "candidate_entries_before_dedup": dedup["candidate_schedule_entries_before_dedup"],
            "canonical_unique_count": len(runs),
            "deduplication": dedup,
            "model_artifact_reuse": old_reuse,
            "pilot_fit_count": len(pilot_specs),
            "pilot_canonical_ids": selected_ids,
            "tier1_fits_remaining_after_pilot": 760 - len(pilot_specs),
            "runs": runs,
        },
        "tier2": tier2_budget_template(),
        "tier3": {"status": "not_run", "fit_count": 0},
        "pilot_configurations": [
            {
                "run_id": spec["run_id"],
                "canonical_key_sha256": spec["canonical_key_sha256"],
                "stage": spec["stage"],
                "label": spec["label"],
                "algorithm": spec["algorithm"],
                "features": spec["features"],
                "feature_count": spec["feature_count"],
                "alpha": spec["alpha"],
                "weight_policy": spec["weight_policy"],
                "weights": spec["weights"],
                "k": spec["k"],
                "covariance_type": spec["covariance_type"],
                "seed": 42,
                "model_params": spec["model_params"],
            }
            for spec in pilot_specs
        ],
    }
    manifest_path = output / "experiment_manifest.json"
    if manifest_path.exists():
        existing = _read_json(manifest_path)
        if existing.get("source_hashes") != manifest["source_hashes"]:
            raise ValueError("Existing experiment manifest source signature changed.")
    save_json(manifest_path, manifest)

    references_manifest = _ensure_fixed_references(output, sample_matrix, sample_hash, scaler_hash)
    distance_dir = output / DISTANCE_DIR
    reference_cache = {}
    for name, matrix, alpha in (
        ("R0", sample_matrix, 0),
        (
            "R1",
            np.ascontiguousarray(
                sample_matrix
                * np.asarray(
                    [group_weights(FEATURES, 1, "rebalanced")[feature] for feature in FEATURES]
                )
            ),
            1,
        ),
    ):
        details = references_manifest["references"][name]
        distance_path = distance_dir / details["file"]
        reference_cache[name] = {
            "path": distance_path,
            "distance": np.load(distance_path, mmap_mode="r", allow_pickle=False),
            "sample_matrix": matrix,
            "alpha": alpha,
        }
    reference_cache["score_positions"] = positions

    distance_tracker = {
        "max_active_bytes": sum(
            (distance_dir / details["file"]).stat().st_size
            for details in references_manifest["references"].values()
        ),
        "native_representation_creation_seconds": [],
    }
    signature = model_signature
    baseline_labels = None
    results: list[dict] = []
    for index, spec in enumerate(pilot_specs, start=1):
        print(
            f"Pilot {index}/{len(pilot_specs)}: {spec['algorithm']} {spec['label']} "
            f"k={spec['k']} cov={spec['covariance_type']} W{int(spec['alpha'] * 4)}",
            flush=True,
        )
        run_settings = {
            "kmeans": _fit_spec(config, spec) if spec["algorithm"] == "KMeans" else None,
            "gmm": _fit_spec(config, spec) if spec["algorithm"] == "GMM" else None,
        }
        row, labels = _run_one(
            spec,
            run_settings,
            fit_matrix,
            screen_matrix,
            sample_matrix,
            reference_cache,
            n_orders,
            baseline_labels,
            output,
            signature,
            distance_tracker,
        )
        if row.get("status") == "failed":
            raise RuntimeError(f"Pilot fit failed: {spec['run_id']}: {row.get('error')}")
        row["status"] = "complete"
        if (
            spec["algorithm"] == "KMeans"
            and spec["features"] == list(FEATURES)
            and spec["alpha"] == 0
        ):
            baseline_labels = labels
        results.append(row)
        matching = next(
            run
            for run in manifest["tier1"]["runs"]
            if run["canonical_key_sha256"] == spec["canonical_key_sha256"]
        )
        matching["status"] = "complete"
        matching["pilot_result"] = row
        manifest["pilot_results"] = results
        save_json(manifest_path, manifest)

    metrics = pd.DataFrame(results)
    metrics_path = output / "pilot_metrics.csv"
    metrics.to_csv(metrics_path, index=False, float_format="%.17g")

    # Tier1 has 102 distinct K-means representations; GMM ablations share these spaces.
    kmeans_results = [row for row in results if row["algorithm"] == "KMeans"]
    gmm_results = [row for row in results if row["algorithm"] == "GMM"]
    km_cost = max(
        row["fit_seconds"]
        + row["predict_seconds"]
        + row["scoring_seconds"]
        + row["checkpoint_io_seconds"]
        for row in kmeans_results
    )
    gmm_cost_by_covariance = {
        covariance: max(
            row["fit_seconds"]
            + row["predict_seconds"]
            + row["posterior_seconds"]
            + row["scoring_seconds"]
            + row["checkpoint_io_seconds"]
            for row in gmm_results
            if row["covariance_type"] == covariance
        )
        for covariance in ("full", "diag")
    }
    distance_times = [row["distance_cache_creation_seconds"] for row in results]
    nonzero_distance_times = [value for value in distance_times if value > 0]
    max_distance_seconds = max(
        [reference["creation_seconds"] for reference in references_manifest["references"].values()]
        + nonzero_distance_times
    )
    kmeans_run_count = 714
    gmm_run_count = 46
    gmm_full_per_fit = gmm_cost_by_covariance["full"]
    gmm_diag_per_fit = gmm_cost_by_covariance["diag"]
    gmm_projection = (
        sum(gmm_full_per_fit * ((k / 3) ** 2) for k in K_VALUES) * 2
        + sum(gmm_diag_per_fit * (k / 3) for k in K_VALUES) * 2
        + 18 * gmm_full_per_fit * ((2 / 3) ** 2)
    )
    total_representations = 102
    pilot_unique_representations = 8
    kmeans_projection = total_representations * sum(k / 3 for k in K_VALUES) * km_cost
    tier1_model_projection = kmeans_projection + gmm_projection
    tier1_distance_projection = max_distance_seconds * total_representations
    tier1_base_pipeline_seconds = preflight.get("stage_timings_seconds", {}).get(
        "total_preflight",
        preflight.get("preprocessing_seconds", 0) + prefix_manifest.get("elapsed_seconds", 0),
    )
    tier1_projection = (
        tier1_base_pipeline_seconds + tier1_model_projection + tier1_distance_projection
    )

    # Pending Tier2 uses an explicit worst-observed-family assumption; it is not a run plan.
    max_gmm_k3 = max(gmm_cost_by_covariance.values())
    confirmation_unit = (
        max_gmm_k3 * (144346 / len(fit_ids)) * (30931 / len(screen_ids))
    )
    resample_unit = max_gmm_k3
    adaptive_projection = 20 * 2 * sum(k / 3 for k in K_VALUES) * km_cost
    tier2_distance_upper = 40 * max_distance_seconds
    tier2_projection = (
        adaptive_projection + 15 * confirmation_unit + 50 * resample_unit + tier2_distance_upper
    )
    system_memory = _system_memory()
    monitor_result = monitor.stop()
    preflight_peak_bytes = int(
        preflight.get("process_tree_memory", {}).get("peak_process_tree_rss_bytes", 0)
    )
    end_to_end_peak_bytes = max(
        preflight_peak_bytes, int(monitor_result["peak_process_tree_rss_bytes"])
    )
    peak_fraction = end_to_end_peak_bytes / system_memory["MemTotal"]
    cache_current_bytes = sum(
        path.stat().st_size for path in distance_dir.glob("reference_*.npy")
    )
    manifest["status"] = "pilot_complete"
    manifest["pilot_fit_count_completed"] = len(results)
    manifest["pilot_elapsed_seconds"] = perf_counter() - started
    manifest["batch_started"] = False
    save_json(manifest_path, manifest)
    budget = {
        "status": "pilot_checkpoint",
        "tier1": {
            "nominal_unique_fit_count": 760,
            "candidate_entries_before_dedup": 768,
            "deduplicated_candidate_entries": 8,
            "canonical_run_count": 760,
            "pilot_completed_count": len(results),
            "pilot_run_ids": [row["run_id"] for row in results],
            "tier1_runs_remaining_after_pilot": 760 - len(results),
            "kmeans_runs": kmeans_run_count,
            "gmm_runs": gmm_run_count,
            "distinct_kmeans_representations": total_representations,
            "pilot_distinct_representations": pilot_unique_representations,
            "reuse_model_fits": 0,
            "reuse_raw_feature_cache": True,
            "reuse_order_level_cache": True,
        },
        "tier2": tier2_budget_template(),
        "pilot_measurements": {
            "total_elapsed_seconds_model_phase": perf_counter() - started,
            "runs": results,
            "fixed_reference_creation_seconds": {
                name: detail["creation_seconds"]
                for name, detail in references_manifest["references"].items()
            },
            "distance_cache_current_bytes": cache_current_bytes,
            "distance_cache_peak_active_bytes": distance_tracker["max_active_bytes"],
            "distance_cache_bytes_limit": 2 * 1024**3,
            "distance_cache_limit_respected": distance_tracker["max_active_bytes"] <= 2 * 1024**3,
            "native_distance_creation_seconds": distance_times,
            "process_tree_memory": monitor_result,
            "preflight_process_tree_peak_rss_bytes": preflight_peak_bytes,
            "end_to_end_process_tree_peak_rss_bytes": end_to_end_peak_bytes,
            "system_memory": system_memory,
            "process_tree_peak_fraction_of_total": peak_fraction,
            "process_tree_60_percent_limit_bytes": int(system_memory["MemTotal"] * 0.6),
            "process_tree_memory_limit_respected": peak_fraction <= 0.6,
        },
        "preflight_measurements": {
            "stage_timings_seconds": preflight.get("stage_timings_seconds", {}),
            "process_tree_memory": preflight.get("process_tree_memory", {}),
        },
        "reliability_cache": {
            "customers": prefix_manifest["cohort"]["customers"],
            "rows": prefix_manifest["checks"]["rows"],
            "exact20_order_users": prefix_manifest["checks"][
                "prefix20_exactly20_order_users"
            ],
            "prefix20_max_abs_error_non_distinct": prefix_manifest["checks"][
                "prefix20_max_abs_error_non_distinct"
            ],
            "recent_orders_per_prefix": prefix_manifest["formula"][
                "recent_orders_per_prefix"
            ],
            "distinct_scan": prefix_manifest["distinct_scan"],
            "parquet_round_trip_equal": prefix_manifest["checks"][
                "parquet_round_trip_equal"
            ],
            "output_bytes": prefix_manifest["output"][
                "truncated_history_features.parquet"
            ]["bytes"],
        },
        "projection": {
            "initial_four_hour_budget_seconds": 14400,
            "tier1_known_preprocessing_seconds": tier1_base_pipeline_seconds,
            "tier1_kmeans_714_fit_predict_scoring_io_seconds": kmeans_projection,
            "tier1_gmm_46_fit_predict_scoring_io_seconds": gmm_projection,
            "tier1_102_representation_distance_build_seconds": tier1_distance_projection,
            "tier1_projected_total_seconds": tier1_projection,
            "tier1_projected_total_hours": tier1_projection / 3600,
            "tier1_projection_within_four_hours": tier1_projection <= 14400,
            "tier2_upper_bound_projected_seconds": tier2_projection,
            "tier2_upper_bound_projected_hours": tier2_projection / 3600,
            "tier1_plus_tier2_upper_bound_seconds": tier1_projection + tier2_projection,
            "assumptions": [
                (
                    "K-means k2..8 model cost uses max observed k3 run cost, "
                    "scaled linearly by k/3."
                ),
                "GMM full/tied costs use observed full-covariance k3 cost scaled by (k/3)^2.",
                "GMM diag/spherical costs use observed diagonal-covariance k3 cost scaled by k/3.",
                (
                    "Native distance cost uses the max observed float64 "
                    "5000x5000 representation build."
                ),
                (
                    "Tier2 is only an upper-bound projection; adaptive sets "
                    "and shortlist remain pending."
                ),
                (
                    "Confirmation projection scales training rows to full official train "
                    "and predictions to validation."
                ),
                "No batch phase is authorized or executed by this checkpoint.",
            ],
            "unmeasured_or_extrapolated": [
                "No GMM spherical or tied fit was included in the pilot.",
                "GMM feature ablations and k values other than3 were extrapolated.",
            ],
        },
        "checkpoint_decision": {
            "tier1_batch_started": False,
            "tier2_started": False,
            "tier3_started": False,
            "test_used": False,
            "requires_explicit_review_before_batch": True,
        },
        "source_hashes": preflight["source_hashes"],
        "code_hash": code_hash,
        "versions": versions,
        "output_hashes": {
            "experiment_manifest.json": checksum(manifest_path),
            "pilot_metrics.csv": checksum(metrics_path),
            "truncated_history_features.parquet": checksum(
                output / "truncated_history_features.parquet"
            ),
            "feature_reliability.csv": checksum(output / "feature_reliability.csv"),
        },
    }
    save_json(output / "execution_budget.json", budget)
    _write_summary(output, budget, metrics)
    return {"manifest": manifest, "budget": budget, "metrics": metrics, "output": output}


def _write_summary(output: Path, budget: dict, metrics: pd.DataFrame) -> None:
    """Write a factual checkpoint summary with measurements and pending counts."""
    reliability = budget["reliability_cache"]
    scan = reliability["distinct_scan"]
    cohort = reliability["customers"]
    exact20 = reliability["exact20_order_users"]
    prefix_rows = reliability["rows"]
    lines = [
        "# Full12 feature weighting pilot checkpoint",
        "",
        "Status: pilot complete; Tier1/Tier2 batch not started; Tier3 not run; test not evaluated.",
        "",
        "## Locked inner scope",
        "",
        "- Official train IDs: 144,346; inner-fit: 115,476; inner-screen: 28,870.",
        "- Fixed inner-screen scoring sample: 5,000; seed42.",
        f"- Prefix cohort: {cohort:,} official-train users with n_orders≥20; three prefixes each.",
        f"- Prefix cache: {prefix_rows:,} rows; exact Parquet round trip; prefix20 max error "
        f"{reliability['prefix20_max_abs_error_non_distinct']:.1f} for "
        f"{exact20:,} users with20 orders.",
        f"- Prior-items parse: {scan['source_rows_scanned']:,} rows "
        f"in{scan['chunks_seen']} chunks; "
        f"{scan['matched_prefix20_item_rows']:,} cohort order≤20 rows matched.",
        f"- Distinct reducer: {scan['partition_count']} user partitions; largest candidate "
        f"partition {scan['maximum_partition_candidate_rows']:,} rows.",
        f"- Recent eligible order counts: {reliability['recent_orders_per_prefix']}.",
        "",
        "## Pilot runs",
        "",
        (
            "| Run | Algorithm | Features | k | Covariance | Fit s | Predict s | "
            "Score s | IO s | Converged |"
        ),
        "|---|---|---:|---:|---|---:|---:|---:|---:|---|",
    ]
    for row in metrics.to_dict(orient="records"):
        lines.append(
            "| {run_id} | {algorithm} | {feature_count} | {k} | {covariance_type} | "
            "{fit_seconds:.3f} | {predict_seconds:.3f} | {scoring_seconds:.3f} | "
            "{checkpoint_io_seconds:.3f} | {converged} |".format(**row)
        )
    lines.extend(
        [
            "",
            "## Matrix and resource ledger",
            "",
            f"- Tier1: {budget['tier1']['canonical_run_count']} canonical fits after "
            f"{budget['tier1']['deduplicated_candidate_entries']} deduped entries; "
            f"{budget['tier1']['pilot_completed_count']} pilot fits completed; "
            f"{budget['tier1']['tier1_runs_remaining_after_pilot']} remain for explicit review.",
            f"- Tier2 upper bound: {budget['tier2']['tier2_fit_upper_bound']} fits; actual "
            f"adaptive/shortlist configurations locked: "
            f"{budget['tier2']['exact_canonical_tier2_run_keys']}.",
            f"- Peak active distance cache: "
            f"{budget['pilot_measurements']['distance_cache_peak_active_bytes']:,} bytes; "
            f"limit: {budget['pilot_measurements']['distance_cache_bytes_limit']:,} bytes.",
            f"- Pilot process-tree peak RSS: "
            f"{budget['pilot_measurements']['end_to_end_process_tree_peak_rss_bytes']:,} bytes; "
            f"system MemTotal: "
            f"{budget['pilot_measurements']['system_memory']['MemTotal']:,} bytes.",
            f"- Tier1 projected elapsed: "
            f"{budget['projection']['tier1_projected_total_seconds']:.1f} s "
            f"({budget['projection']['tier1_projected_total_hours']:.2f} h).",
            f"- Tier2 upper-bound projected elapsed: "
            f"{budget['projection']['tier2_upper_bound_projected_seconds']:.1f} s "
            f"({budget['projection']['tier2_upper_bound_projected_hours']:.2f} h).",
            "- Forecast assumptions and extrapolated GMM families are in "
            "`execution_budget.json`.",
            "",
            "## Output files",
            "",
            "- `experiment_manifest.json`: canonical760-run Tier1 matrix and "
            "Tier2 pending template.",
            "- `execution_budget.json`: measured pilot costs, cache/memory and projections.",
            "- `truncated_history_features.parquet` and `feature_reliability.csv`: "
            "raw prefix features and summaries.",
            "- `pilot_metrics.csv`: per-run fit, predict, scoring, metrics and warnings.",
        ]
    )
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    """Run exactly the approved pilot and stop before all Tier1/Tier2 batch work."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    result = run_pilot()
    print(
        json.dumps(
            {
                "status": result["manifest"]["status"],
                "pilot_fits": result["budget"]["tier1"]["pilot_completed_count"],
                "tier1_remaining": result["budget"]["tier1"]["tier1_runs_remaining_after_pilot"],
                "tier1_projected_hours": result["budget"]["projection"][
                    "tier1_projected_total_hours"
                ],
                "output": str(result["output"]),
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
