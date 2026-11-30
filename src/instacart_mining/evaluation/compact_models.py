"""Isolated, manifest-driven train-only runner for Compact Plans 03 and 04."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from instacart_mining.evaluation.plan02_pca import compare_partitions


def digest(value: object) -> str:
    """Hash canonical JSON metadata."""
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path: Path, data: dict) -> None:
    """Publish metadata last using an atomic rename."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    os.replace(temp, path)


def read_table(path: Path) -> pd.DataFrame:
    """Read a supplied aggregate table; never read raw/test datasets implicitly."""
    return pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)


def load_bundle(manifest_path: Path) -> dict:
    """Validate approved upstream contract and preserve ordered evaluation IDs."""
    manifest_path = Path(manifest_path).resolve()
    meta = json.loads(manifest_path.read_text())
    if meta.get("status") != "complete" or meta.get("approved") is not True:
        raise ValueError("Dependency gate: complete approved upstream manifest required")
    for key in ("source_hash", "history_column", "representations", "sample_ids_path"):
        if not meta.get(key):
            raise ValueError(f"Missing upstream field: {key}")
    for name, expected in meta.get("output_hashes", {}).items():
        if hashlib.sha256((manifest_path.parent / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Input artifact checksum mismatch")
    tables = {}
    for split in ("train", "validation"):
        path = manifest_path.parent / meta[f"{split}_path"]
        frame = read_table(path)
        if "split" in frame and not frame["split"].eq(split).all():
            raise ValueError("Unexpected split; test is locked")
        frame = frame.set_index("user_id")
        if not frame.index.is_unique:
            raise ValueError("Duplicate customer IDs")
        if frame.index.hasnans or frame.empty:
            raise ValueError("Empty or missing IDs")
        tables[split] = frame
    if not tables["train"].index.intersection(tables["validation"].index).empty:
        raise ValueError("Train/validation ID leakage")
    sample = read_table(manifest_path.parent / meta["sample_ids_path"]).user_id
    if sample.duplicated().any() or len(sample) != meta.get("scoring_sample_size", 5000):
        raise ValueError("Fixed scoring sample size/IDs mismatch")
    indices = tables["validation"].index.get_indexer(sample)
    if (indices < 0).any():
        raise ValueError("Scoring IDs outside validation")
    reps = meta["representations"]
    if len(reps) != 1:
        raise ValueError("Require exactly one approved representation")
    if (meta.get("representation_mode") != "single_h2"
            and sum(r.get("baseline", False) for r in reps) != 1):
        raise ValueError("Legacy mode requires exactly one baseline representation")
    if len({r["id"] for r in reps}) != len(reps):
        raise ValueError("Duplicate representation ID")
    for rep in reps:
        cols = rep["features"]
        if not cols or len(set(cols)) != len(cols):
            raise ValueError("Ordered feature list must be unique")
        if len(rep["weights"]) != len(cols) or not np.isfinite(rep["weights"]).all():
            raise ValueError("Weight vector mismatch")
        for frame in tables.values():
            if not np.isfinite(frame[cols].to_numpy(dtype=float)).all():
                raise ValueError("Nonfinite features; no implicit imputation")
    history = tables["validation"][meta["history_column"]].to_numpy(float)
    if not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("Invalid history counts")
    actual = {k: digest(v.index.tolist()) for k, v in tables.items()}
    if meta.get("split_hashes", actual) != actual:
        raise ValueError("Split ID hashes mismatch")
    meta["_evaluation_hash"] = digest(tables["validation"].to_dict("split"))
    meta["_sample_hash"] = digest(sample.tolist())
    return {
        **tables,
        "manifest": meta,
        "representations": reps,
        "sample_indices": indices,
        "manifest_path": manifest_path,
    }


class RepresentationPipeline:
    """Apply declared transforms, train scaler, weights, then optional full PCA."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.scaler = StandardScaler()
        self.pca = None
        self.frozen = spec.get("frozen_state")

    def raw_transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Transform declared ordered columns without estimating parameters."""
        result = frame[self.spec["features"]].to_numpy(dtype=float).copy()
        for j, name in enumerate(self.spec["features"]):
            transform = self.spec.get("transforms", {}).get(name, "identity")
            if transform == "log1p":
                if (result[:, j] < 0).any():
                    raise ValueError("Negative log1p input")
                result[:, j] = np.log1p(result[:, j])
            elif transform == "signed_log1p":
                result[:, j] = np.sign(result[:, j]) * np.log1p(abs(result[:, j]))
            elif transform != "identity":
                raise ValueError(f"Unsupported transform: {transform}")
        if not np.isfinite(result).all():
            raise ValueError("Nonfinite transformed features")
        return result

    def fit(self, frame: pd.DataFrame) -> RepresentationPipeline:
        """Fit only on explicitly supplied training customers."""
        if self.frozen:
            return self
        values = self.scaler.fit_transform(self.raw_transform(frame)) * self.spec["weights"]
        if self.spec.get("pca"):
            self.pca = PCA(n_components=self.spec["pca"]["n_components"], svd_solver="full")
            self.pca.fit(values)
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        """Apply the fixed fitted pipeline to any aligned raw aggregate table."""
        if self.frozen:
            state = self.frozen
            values = (
                (self.raw_transform(frame) - np.asarray(state["mean"])) / np.asarray(state["scale"])
            ) * self.spec["weights"]
            if self.spec.get("pca"):
                values = (values - np.asarray(state["pca_mean"])) @ np.asarray(
                    state["components"]
                ).T
            return values
        values = self.scaler.transform(self.raw_transform(frame)) * self.spec["weights"]
        return self.pca.transform(values) if self.pca is not None else values


def model_parameters(config: dict) -> dict:
    """Return locked core parameters; n_init counts as one fit."""
    if config["algorithm"] == "kmeans":
        return dict(
            n_clusters=config["k"],
            random_state=config.get("seed", 42),
            init="k-means++",
            algorithm="lloyd",
            n_init=10,
            max_iter=300,
            tol=1e-4,
        )
    if config["algorithm"] != "gmm" or config["covariance_type"] not in (
        "spherical",
        "diag",
        "tied",
        "full",
    ):
        raise ValueError("Only locked K-means/GMM are supported")
    return dict(
        n_components=config["k"],
        covariance_type=config["covariance_type"],
        random_state=config.get("seed", 42),
        n_init=5,
        init_params="kmeans",
        max_iter=300,
        tol=1e-3,
        reg_covar=1e-6,
    )


def canonical_key(
    bundle: dict, rep: dict, config: dict, train_indices: np.ndarray | None = None
) -> str:
    """Bind exact values, ordered IDs, preprocessing and library versions."""
    train = bundle["train"] if train_indices is None else bundle["train"].iloc[train_indices]
    columns = rep["features"]
    return digest(
        dict(
            source=bundle["manifest"]["source_hash"],
            rep=rep,
            ids=train.index.tolist(),
            values=digest(train[columns].to_dict("split")),
            parameters=model_parameters(config),
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            python=platform.python_version(),
        )
    )


def fit_candidate(
    bundle: dict, rep: dict, config: dict, train_indices: np.ndarray | None = None
) -> dict:
    """Fit one candidate and score validation against fixed full-train baseline."""
    train = bundle["train"] if train_indices is None else bundle["train"].iloc[train_indices]
    validation = bundle["validation"]
    fit_rep = dict(rep)
    if train_indices is not None:
        fit_rep.pop("frozen_state", None)
    pipeline = RepresentationPipeline(fit_rep).fit(train)
    x, y = pipeline.transform(train), pipeline.transform(validation)
    params = model_parameters(config)
    model = KMeans(**params) if config["algorithm"] == "kmeans" else GaussianMixture(**params)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(x)
    fit_seconds = time.perf_counter() - start
    start = time.perf_counter()
    train_labels, labels = model.predict(x), model.predict(y)
    posterior = model.predict_proba(y) if config["algorithm"] == "gmm" else None
    predict_seconds = time.perf_counter() - start
    start = time.perf_counter()
    sample = bundle["sample_indices"]
    baseline = dict(bundle["representations"][0], pca=None)
    reference = RepresentationPipeline(baseline).fit(bundle["train"]).transform(validation)
    metrics = compare_partitions(
        y[sample],
        labels[sample],
        {
            (
                "H2" if bundle["manifest"].get("representation_mode") == "single_h2" else "R0"
            ): reference[sample]
        },
        None,
    )
    from instacart_mining.evaluation.plan03_diagnostics import history_eta_squared

    metrics["history_eta_squared"] = history_eta_squared(
        validation[bundle["manifest"]["history_column"]].to_numpy(), labels
    )
    for name, values in [
        ("native", y),
        (
            ("H2" if bundle["manifest"].get("representation_mode") == "single_h2" else "R0"),
            reference,
        ),
    ]:
        metrics[f"calinski_harabasz_{name}"] = (
            float(calinski_harabasz_score(values[sample], labels[sample]))
            if 1 < len(np.unique(labels[sample])) < len(sample)
            else None
        )
    counts = np.bincount(labels, minlength=config["k"])
    metrics.update(
        fit_seconds=fit_seconds,
        predict_seconds=predict_seconds,
        score_seconds=time.perf_counter() - start,
        n_iter=int(model.n_iter_),
        min_cluster_share=float(counts.min() / len(labels)),
        observed_clusters=int(np.count_nonzero(counts)),
        warnings=[str(w.message) for w in caught],
    )
    if posterior is not None:
        metrics.update(
            aic=float(model.aic(x)),
            bic=float(model.bic(x)),
            validation_log_likelihood=float(model.score(y)),
            converged=bool(model.converged_),
            lower_bound=float(model.lower_bound_),
        )
    else:
        metrics.update(
            inertia_train=float(model.inertia_),
            validation_mean_squared_distance=float(
                np.min(model.transform(y), axis=1).__pow__(2).mean()
            ),
            converged=not bool(caught) and model.n_iter_ < 300,
        )
    return dict(
        pipeline=pipeline,
        model=model,
        train_labels=train_labels,
        validation_labels=labels,
        posterior=posterior,
        metrics=metrics,
        config=config,
        rep_id=rep["id"],
        train_ids=train.index.to_numpy(),
        validation_ids=validation.index.to_numpy(),
        evaluation_hash=bundle["manifest"]["_evaluation_hash"],
        sample_hash=bundle["manifest"]["_sample_hash"],
        fit_key=canonical_key(bundle, rep, config, train_indices),
    )


def save_checkpoint(path: Path, result: dict) -> None:
    """Publish run payload atomically; never overwrite another fit key."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    temporary = path.with_suffix(".tmp")
    joblib.dump(result, temporary)
    os.replace(temporary, path)


def load_checkpoint(path: Path, key: str) -> dict:
    """Load trusted local checkpoint after validating exact fit identity."""
    result = joblib.load(path)
    if result["fit_key"] != key:
        raise ValueError("Reuse fit key mismatch")
    expected_class = KMeans if result["config"]["algorithm"] == "kmeans" else GaussianMixture
    if type(result["model"]) is not expected_class:
        raise ValueError("Estimator class signature mismatch")
    actual = result["model"].get_params()
    if any(actual.get(k) != v for k, v in model_parameters(result["config"]).items()):
        raise ValueError("Estimator parameter signature mismatch")
    return result


def score_candidate(bundle: dict, result: dict) -> dict:
    """Re-score an exact fitted model on updated evaluation IDs without any refit."""
    result = dict(result)
    start = time.perf_counter()
    values = result["pipeline"].transform(bundle["validation"])
    model = result["model"]
    labels = model.predict(values)
    sample = bundle["sample_indices"]
    baseline = dict(bundle["representations"][0], pca=None)
    reference_pipeline = RepresentationPipeline(baseline).fit(bundle["train"])
    reference = reference_pipeline.transform(bundle["validation"])
    metrics = dict(result["metrics"])
    metrics.update(
        compare_partitions(
            values[sample],
            labels[sample],
            {
                (
                    "H2" if bundle["manifest"].get("representation_mode") == "single_h2" else "R0"
                ): reference[sample]
            },
            None,
        )
    )
    from instacart_mining.evaluation.plan03_diagnostics import history_eta_squared

    metrics["history_eta_squared"] = history_eta_squared(
        bundle["validation"][bundle["manifest"]["history_column"]].to_numpy(), labels
    )
    for name, matrix in [
        ("native", values),
        (
            ("H2" if bundle["manifest"].get("representation_mode") == "single_h2" else "R0"),
            reference,
        ),
    ]:
        metrics[f"calinski_harabasz_{name}"] = (
            float(calinski_harabasz_score(matrix[sample], labels[sample]))
            if 1 < len(np.unique(labels[sample])) < len(sample)
            else None
        )
    counts = np.bincount(labels, minlength=result["config"]["k"])
    metrics.update(
        min_cluster_share=float(counts.min() / len(labels)),
        observed_clusters=int(np.count_nonzero(counts)),
        score_seconds=time.perf_counter() - start,
    )
    if result["config"]["algorithm"] == "gmm":
        result["posterior"] = model.predict_proba(values)
        metrics["validation_log_likelihood"] = float(model.score(values))
    else:
        metrics["validation_mean_squared_distance"] = float(
            (np.min(model.transform(values), axis=1) ** 2).mean()
        )
    result.update(
        metrics=metrics,
        validation_labels=labels,
        validation_ids=bundle["validation"].index.to_numpy(),
        evaluation_hash=bundle["manifest"]["_evaluation_hash"],
        sample_hash=bundle["manifest"]["_sample_hash"],
    )
    return result
