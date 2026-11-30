"""Isolated, dependency-gated Plan02 orchestration over published native matrices.

File I/O is confined to this entrypoint adapter. Upstream inputs are read-only.
"""

from __future__ import annotations

import json
import os
import re
import resource
import time
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import adjusted_rand_score, pairwise_distances_argmin
from threadpoolctl import threadpool_limits

from style_experiment_io import checksum, save_json

KMEANS = dict(init="k-means++", algorithm="lloyd", n_init=10, max_iter=300, tol=1e-4)
H2_FEATURES = [
    "mean_gap",
    "gap_iqr",
    "mean_basket",
    "basket_iqr",
    "expected_distinct_3_orders",
    "basket_jaccard_mean",
    "daytime_order_share",
    "hour_pairwise_concentration",
    "weekday_pairwise_concentration",
]

CORE = dict(
    hopkins_seeds=list(range(2000, 2030)),
    hopkins_m=250,
    vat_seeds=[2100, 2101, 2102],
    vat_n=1500,
    sample_fit=5000,
    sample_eval=2000,
    B=20,
)
TOY = dict(
    hopkins_seeds=[2000],
    hopkins_m=12,
    vat_seeds=[2100],
    vat_n=24,
    sample_fit=40,
    sample_eval=24,
    B=2,
)
ROOT = Path(__file__).resolve().parents[3]


def digest(value: Any) -> str:
    """Hash a strict JSON canonical value."""
    return sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def clean(value: Any) -> Any:
    """Normalize NumPy and nonfinite diagnostic values for strict JSON."""
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list, np.ndarray)):
        return [clean(v) for v in value]
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def model_key(geometry: dict, k: int) -> str:
    """Bind the native geometry, ordered IDs and exact numerical model protocol."""
    if "fit_matrix_sha256" in geometry:
        geometry = {
            key: value
            for key, value in geometry.items()
            if key not in ("matrix_sha256", "eval_ids_sha256", "eval_matrix_sha256")
        }
    return digest(
        dict(
            geometry=geometry,
            k=k,
            algorithm="KMeans",
            seed=42,
            params=KMEANS,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
        )
    )


def _file(base: Path, entry: dict) -> Path:
    path = (base / entry["path"]).resolve()
    if not path.is_file() or checksum(path) != entry["sha256"]:
        raise ValueError(f"Input checksum mismatch or missing file: {path}")
    return path


def _npz(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        if any("test" in key.lower() for key in archive.files):
            raise ValueError("Test arrays remain locked")
        return {k: archive[k] for k in archive.files}


def _arrays(data: dict, columns: list[str]) -> None:
    for scope in ("fit", "eval"):
        x, ids = data[scope], data[f"{scope}_ids"]
        if (
            x.ndim != 2
            or x.shape[1] != len(columns)
            or len(x) != len(ids)
            or len(np.unique(ids)) != len(ids)
            or not np.isfinite(x).all()
        ):
            raise ValueError("Invalid matrix shape, IDs, columns or finite values; no imputation")
    if np.intersect1d(data["fit_ids"], data["eval_ids"]).size:
        raise ValueError("Fit/eval ID overlap")
    if len(columns) != len(set(columns)) or not columns:
        raise ValueError("Ordered columns must be nonempty and unique")
    for scope in ("fit", "eval"):
        history = data[f"{scope}_n_orders"]
        if (
            history.shape != (len(data[scope]),)
            or not np.isfinite(history).all()
            or (history < 0).any()
        ):
            raise ValueError("History context must be finite nonnegative and ID aligned")
    positions = data["score_positions"]
    if (
        positions.ndim != 1
        or positions.dtype.kind not in "iu"
        or len(np.unique(positions)) != len(positions)
        or len(positions) < 3
        or positions.min() < 0
        or positions.max() >= len(data["eval"])
    ):
        raise ValueError("Invalid locked metric sample positions")


def load_inputs(path: Path) -> tuple[dict, dict]:
    """Read only complete, approved manifests; reject test scopes and changed payloads."""
    if not path.is_file():
        raise ValueError("Dependency gate: published upstream manifest is missing")
    spec = json.loads(path.read_text())
    if spec.get("status") != "complete" or spec.get("approved") is not True:
        raise ValueError("Dependency gate: published and approved upstream required")
    if spec.get("schema_version") != 1 or spec.get("prior_only") is not True:
        raise ValueError("Unsupported schema or non-prior feature source")
    if spec.get("fit_scope") not in ("inner_fit", "train") or spec.get("eval_scope") not in (
        "inner_screen",
        "validation",
    ):
        raise ValueError("Only train/inner-fit and screen/validation scopes allowed; test locked")
    definitions = spec.get("representations", [])
    if not 1 <= len(definitions) <= 3:
        raise ValueError("Expected 1..3 input representations")
    single_h2 = spec.get("representation_mode") == "single_h2"
    if not single_h2 and sum(bool(r.get("baseline")) for r in definitions) != 1:
        raise ValueError("Exactly one upstream-designated native W0 anchor required")
    if single_h2:
        if (
            len(definitions) != 1
            or definitions[0]["columns"] != H2_FEATURES
            or definitions[0]["id"] != "H2"
        ):
            raise ValueError("Single H2 mode requires exactly the ordered nine H2 features")
    reps, signatures = {}, set()
    for item in definitions:
        name = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in reps:
            raise ValueError("Unsafe or duplicate representation ID")
        if not item.get("rationale") or not item.get("pipeline"):
            raise ValueError("Selection rationale and complete pipeline provenance required")
        pipeline = item["pipeline"]
        for key in ("transform", "scaler", "weights", "fit_ids_sha256", "source_sha256"):
            if key not in pipeline:
                raise ValueError(f"Missing pipeline provenance: {key}")
        if item.get("baseline") and any(float(w) != 1 for w in pipeline["weights"]):
            raise ValueError("Baseline must use W0 unit weights")
        if single_h2 and any(float(w) != 1 for w in pipeline["weights"]):
            raise ValueError("H2 must use W0 unit weights")
        data = _npz(_file(path.parent, item["matrix"]))
        _arrays(data, item["columns"])
        if pipeline["fit_ids_sha256"] != digest(data["fit_ids"].tolist()):
            raise ValueError("Pipeline fit IDs do not match matrix fit IDs")
        if len(pipeline["weights"]) != len(item["columns"]):
            raise ValueError("Weights must follow ordered columns")
        signature = digest(
            dict(
                fit=sha256(data["fit"].tobytes()).hexdigest(),
                evaluation=sha256(data["eval"].tobytes()).hexdigest(),
                pipeline=pipeline,
                columns=item["columns"],
            )
        )
        if signature in signatures:
            raise ValueError("Duplicate representation geometry/protocol")
        signatures.add(signature)
        if reps:
            first = next(iter(reps.values()))["data"]
            for key in ("fit_ids", "eval_ids", "score_positions"):
                if not np.array_equal(first[key], data[key]):
                    raise ValueError("All representations must share ordered fit/eval/metric IDs")
            for key in ("fit_n_orders", "eval_n_orders"):
                if not np.array_equal(first[key], data[key]):
                    raise ValueError("All representations must share identical history context")
        reps[name] = dict(
            spec=item,
            data=data,
            geometry=dict(
                matrix_sha256=item["matrix"]["sha256"],
                fit_matrix_sha256=sha256(data["fit"].tobytes()).hexdigest(),
                eval_matrix_sha256=sha256(data["eval"].tobytes()).hexdigest(),
                pipeline=pipeline,
                columns=item["columns"],
                fit_ids_sha256=digest(data["fit_ids"].tolist()),
                eval_ids_sha256=digest(data["eval_ids"].tolist()),
            ),
        )
    if not single_h2 and "R0" not in spec.get("references", {}):
        raise ValueError("R0 fixed reference required")
    for ref in ("R0", "R1"):
        entry = spec.get("references", {}).get(ref)
        if entry is None:
            if ref == "R0":
                raise ValueError("R0 fixed reference required")
            continue
        reference = _npz(_file(path.parent, entry))
        if not np.array_equal(reference["eval_ids"], next(iter(reps.values()))["data"]["eval_ids"]):
            raise ValueError("Reference eval IDs disagree")
        if (
            reference["eval"].ndim != 2
            or len(reference["eval"]) != len(reference["eval_ids"])
            or reference["eval"].shape[1] < 1
            or not np.isfinite(reference["eval"]).all()
        ):
            raise ValueError("Reference contains nonfinite values")
        baseline = next(iter(reps.values()))
        if not single_h2:
            baseline = next(r for r in reps.values() if r["spec"].get("baseline"))
            if ref == "R0" and not np.array_equal(reference["eval"], baseline["data"]["eval"]):
                raise ValueError("R0 must equal legacy baseline geometry")
        if single_h2 or ref == "R1":
            if entry.get("fit_ids_sha256") != digest(baseline["data"]["fit_ids"].tolist()):
                raise ValueError(f"{ref} fit IDs disagree with candidate comparison protocol")
            if single_h2:
                if entry.get("eval_ids_sha256") != digest(baseline["data"]["eval_ids"].tolist()):
                    raise ValueError(f"{ref} eval IDs disagree with candidate comparison protocol")
                pipeline = entry.get("pipeline", {})
                if not entry.get("source_sha256") or not entry.get("rationale"):
                    raise ValueError(f"{ref} independent provenance required")
                if pipeline.get("source_sha256") != entry["source_sha256"]:
                    raise ValueError(f"{ref} source provenance mismatch")
                if not np.array_equal(reference.get("fit_ids"), baseline["data"]["fit_ids"]):
                    raise ValueError(f"{ref} ordered fit IDs disagree")
                values = reference.get("fit")
                if (
                    values is None
                    or values.shape != (len(reference["fit_ids"]), reference["eval"].shape[1])
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"{ref} finite aligned fit matrix required")
    return spec, reps


def _csv(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(clean(rows))
    for column in frame:
        if frame[column].map(lambda v: isinstance(v, (list, dict))).any():
            frame[column] = frame[column].map(
                lambda v: json.dumps(v, allow_nan=False) if isinstance(v, (list, dict)) else v
            )
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def _save_npz(path: Path, **arrays: Any) -> None:
    with path.with_suffix(".tmp").open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    path.with_suffix(".tmp").replace(path)


class Experiment:
    """Plan02 CLI service with immutable binding and per-job atomic checkpoints."""

    def __init__(
        self, upstream: Path, output: Path, toy: bool = False, authorize_batch: bool = False
    ):
        self.upstream = upstream.resolve()
        self.output = output.resolve()
        # Production output is strictly owned; never write into an upstream directory.
        if not toy and not self.output.is_relative_to(ROOT / "artifacts/compact/plan02"):
            raise ValueError("Production output must be under artifacts/compact/plan02")
        if self.upstream.is_relative_to(self.output):
            raise ValueError("Output must be separate from upstream inputs")
        self.spec, self.reps = load_inputs(self.upstream)
        if toy != bool(self.spec.get("toy", False)):
            raise ValueError("Toy/production mode mismatch")
        self.toy, self.authorized = toy, authorize_batch
        self.settings = TOY if toy else CORE
        self.output.mkdir(parents=True, exist_ok=True)
        (self.output / "checkpoints").mkdir(exist_ok=True)
        (self.output / "models").mkdir(exist_ok=True)
        self.binding = dict(
            upstream_sha256=checksum(self.upstream),
            settings=self.settings,
            toy=toy,
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            code={
                str(p.relative_to(ROOT)): checksum(p)
                for p in sorted((ROOT / "src").rglob("plan02_*.py"))
            },
        )
        binding_path = self.output / "binding.json"
        if binding_path.exists() and json.loads(binding_path.read_text()) != self.binding:
            raise ValueError("Immutable run binding changed; choose a new output run directory")
        if not binding_path.exists():
            save_json(binding_path, self.binding)

    def _gate(self) -> None:
        self._integrity()
        if not self.toy and not self.authorized:
            raise ValueError(
                "Dependency gate: explicit resource authorization --authorize-batch required"
            )
        if not self.toy and any(
            int(os.environ.get(k, "99")) > 4
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
        ):
            raise ValueError("Set OMP_NUM_THREADS/OPENBLAS_NUM_THREADS/MKL_NUM_THREADS <=4")
        if not self.toy:
            budget = self.spec.get("resources", {})
            if budget.get("approved") is not True or budget.get("memory_quota_bytes", 0) <= 0:
                raise ValueError(
                    "Approved resource budget and memory quota required in input contract"
                )
            if any(len(r["data"]["score_positions"]) != 5000 for r in self.reps.values()):
                raise ValueError("Production PCA metric sample must use locked 5000 upstream IDs")
        if any(
            len(r["data"]["fit"])
            < max(self.settings["sample_fit"], self.settings["vat_n"], self.settings["hopkins_m"])
            or len(r["data"]["eval"]) < self.settings["sample_eval"]
            for r in self.reps.values()
        ):
            raise ValueError("Dependency gate: insufficient rows for locked sample protocol")

    def _integrity(self) -> None:
        if checksum(self.upstream) != self.binding["upstream_sha256"]:
            raise ValueError("Upstream manifest changed during execution")
        for item in self.spec["representations"]:
            _file(self.upstream.parent, item["matrix"])
        for entry in self.spec["references"].values():
            _file(self.upstream.parent, entry)

    def _limits(self) -> None:
        """Refuse a next job when measured limits are already exhausted."""
        if self.toy:
            return
        quota = self.spec["resources"]["memory_quota_bytes"]
        if resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 > 0.6 * quota:
            raise ValueError("Memory ceiling exceeded (60% of approved quota)")
        files = [p for p in self.output.rglob("*") if p.is_file()]
        if sum(p.stat().st_size for p in files) > 10 * 1024**3:
            raise ValueError("Artifact ceiling exceeded (10 GiB)")
        records = [json.loads(p.read_text()) for p in (self.output / "checkpoints").glob("*.json")]
        if sum(r.get("seconds", 0) for r in records) > 4 * 3600:
            raise ValueError("Cumulative execution ceiling exceeded (4 hours)")

    @contextmanager
    def _exclusive(self):
        lock = self.output / ".writer.lock"
        host_lock = ROOT / "artifacts/compact/plan02/.host-batch.lock"
        host_handle = None
        if not self.toy:
            host_lock.parent.mkdir(parents=True, exist_ok=True)
            try:
                host_handle = host_lock.open("x")
                host_handle.write(f"{os.getpid()} {self.output}")
                host_handle.close()
            except FileExistsError as exc:
                raise ValueError(
                    "Plan02 host batch already locked; inspect before continuing"
                ) from exc
        try:
            handle = lock.open("x")
        except FileExistsError as exc:
            if host_handle is not None:
                host_lock.unlink()
            raise ValueError(
                "Another writer or interrupted stage owns .writer.lock; inspect first"
            ) from exc
        handle.write(str(os.getpid()))
        handle.close()
        try:
            with threadpool_limits(limits=1):
                yield
        finally:
            lock.unlink()
            if host_handle is not None:
                host_lock.unlink()

    def _checkpoint(self, name: str, function: Any) -> dict:
        path = self.output / "checkpoints" / f"{name}.json"
        if path.exists():
            result = json.loads(path.read_text())
            for entry in result.get("payloads", []):
                _file(self.output, entry)
            return result
        start = time.perf_counter()
        self._limits()
        result = function()
        result.update(
            seconds=time.perf_counter() - start,
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        )
        save_json(path, clean(result))
        return clean(result)

    def preflight(self) -> dict:
        """Validate input geometry and state the exact pre-PCA fit ceiling; never fit."""
        self._integrity()
        counts = [len(rep["data"]["fit"]) for rep in self.reps.values()]
        eval_counts = [len(rep["data"]["eval"]) for rep in self.reps.values()]
        sample_ok = (
            min(counts) >= self.settings["sample_fit"]
            and min(eval_counts) >= self.settings["sample_eval"]
        )
        reuse_count = sum(
            self._reuse(rep, k) is not None for rep in self.reps.values() for k in range(2, 9)
        )
        result = dict(
            status="ready" if sample_ok else "blocked_sample_size",
            input_representations=list(self.reps),
            fit_upper_bound=322 * len(self.reps) - reuse_count,
            verified_P0_reuse_count=reuse_count,
            sample_fits_per_final_rep=308,
            new_fits_exact=None,
            exact_count_gate="PCA q90, B2 final lock and exact reuse signatures",
            sample_sizes=self.settings,
            test_access=False,
            resource_approved=self.authorized,
            distance_bytes_upper_estimate=6 * self.settings["vat_n"] ** 2 * 8,
            R1_available="R1" in self.spec.get("references", {}),
        )
        save_json(self.output / "preflight.json", result)
        self.budget()
        return result

    def budget(self) -> dict:
        """Compute remaining fits after PCA/selection gates without inventing upstream reuse."""
        records = [json.loads(p.read_text()) for p in (self.output / "checkpoints").glob("*.json")]
        fits = [r for r in records if r.get("stage") in ("pca", "null")]
        lock = self.output / "final_lock.json"
        final_count = len(self._locked()) if lock.exists() else None
        expected_null = (8 + 15 * self.settings["B"]) * final_count if final_count else None
        attempted_null = sum(r.get("stage") == "null" for r in fits)
        result = dict(
            status="exact_after_final_lock" if lock.exists() else "pending_PCA_B2_lock",
            input_representations=len(self.reps),
            final_representations=final_count,
            nominal_core_ceiling_before_reuse=322 * len(self.reps),
            expected_null_fits=expected_null,
            attempted_null_fits=attempted_null,
            remaining_null_fits=expected_null - attempted_null
            if expected_null is not None
            else None,
            new_fits_executed=sum(not r.get("reused", False) for r in fits),
            reused_fits=sum(r.get("reused", False) for r in fits),
            PCA_not_counted=True,
            formula="7*R_input + 7*R_valid_PCA90 - exact_P0_reuse + 308*R_final (core)",
            note="Failed attempts remain checkpointed; no automatic refit or added variants",
        )
        save_json(self.output / "batch_budget.json", result)
        return result

    def _references(self, positions: np.ndarray) -> dict:
        references = {
            name: _npz(_file(self.upstream.parent, entry))["eval"][positions]
            for name, entry in self.spec["references"].items()
        }
        if self.spec.get("representation_mode") == "single_h2":
            references["H2"] = next(iter(self.reps.values()))["data"]["eval"][positions]
        return references

    def _reuse(self, rep: dict, k: int) -> dict | None:
        """Accept exported centers/labels only when the full normalized key matches."""
        entries = rep["spec"].get("reuse", {})
        entry = entries.get(str(k))
        if entry is None:
            return None
        if entry["model_key"] != model_key(rep["geometry"], k):
            raise ValueError("Declared upstream reuse key mismatch; no silent refit")
        data = _npz(_file(self.upstream.parent, entry))
        if data["centers"].shape != (k, rep["data"]["fit"].shape[1]):
            raise ValueError("Upstream centers disagree with k/geometry")
        for scope in ("fit", "eval"):
            if not np.array_equal(data[f"{scope}_ids"], rep["data"][f"{scope}_ids"]):
                raise ValueError("Upstream reuse IDs mismatch")
            expected = pairwise_distances_argmin(rep["data"][scope], data["centers"])
            if not np.array_equal(expected, data[f"{scope}_labels"]):
                raise ValueError("Upstream reuse label replay mismatch")
        return data

    def _fit(self, name: str, rep: dict, k: int, stage: str) -> dict:
        from instacart_mining.evaluation.plan02_pca import compare_partitions, fit_kmeans

        key = model_key(rep["geometry"], k)
        job = f"{stage}_{name}_k{k}_{key[:12]}"

        def execute():
            reused = self._reuse(rep, k) if stage == "pca" else None
            data = rep["data"]
            if reused is None:
                model, row, train_y, eval_y = fit_kmeans(data["fit"], data["eval"], k)
            else:
                model, train_y, eval_y = None, reused["fit_labels"], reused["eval_labels"]
                inertia = np.square(data["fit"] - reused["centers"][train_y]).sum()
                row = dict(status="complete", inertia=float(inertia))
            payloads = []
            if train_y is not None:
                target = self.output / "models" / f"{job}.npz"
                _save_npz(
                    target,
                    fit_labels=train_y,
                    eval_labels=eval_y,
                    fit_ids=data["fit_ids"],
                    eval_ids=data["eval_ids"],
                    centers=reused["centers"] if reused is not None else model.cluster_centers_,
                )
                payloads = [
                    dict(path=str(target.relative_to(self.output)), sha256=checksum(target))
                ]
            return dict(
                row,
                k=k,
                representation=name,
                stage=stage,
                model_key=key,
                reused=reused is not None,
                payloads=payloads,
            )

        fitted = self._checkpoint(job + "_fit", execute)

        def score():
            row = dict(fitted)
            if row["payloads"]:
                labels = _npz(self.output / row["payloads"][0]["path"])["eval_labels"]
                data = rep["data"]
                positions = data["score_positions"]
                row.update(
                    compare_partitions(
                        data["eval"][positions],
                        labels[positions],
                        self._references(positions) if stage == "pca" else {},
                        data["eval_n_orders"][positions] if stage == "pca" else None,
                    )
                )
            return dict(row, stage="scoring")

        return self._checkpoint(job + "_score", score)

    def pca(self) -> None:
        """Fit full PCA on fit rows; run P0/PCA90 k2..8 with paired evaluations."""
        from instacart_mining.evaluation.plan02_pca import pca_diagnostics
        from instacart_mining.visualization.plan02_report import render_pca

        self._gate()
        with self._exclusive():
            registry, metrics, loadings = [], [], []
            for name, rep in self.reps.items():
                data = rep["data"]
                pca, diagnostic, rows = pca_diagnostics(
                    data["fit"], data["eval"], rep["spec"]["columns"], data["fit_n_orders"]
                )
                diagnostic.update(
                    fit_split=self.spec["fit_scope"],
                    pc1_history_split=self.spec["fit_scope"],
                    bss_labels_split=self.spec["fit_scope"],
                )
                for row in rows:
                    loadings.append(dict(representation=name, **row))
                if diagnostic["explained_variance_ratio"] is not None:
                    render_pca(
                        self.output,
                        name,
                        pca.transform(data["fit"])[:, :2],
                        pca.explained_variance_ratio_,
                    )
                basis_path = self.output / "models" / f"{name}_pca.npz"
                _save_npz(
                    basis_path,
                    components=pca.components_,
                    mean=pca.mean_,
                    explained_variance=pca.explained_variance_,
                    explained_variance_ratio=pca.explained_variance_ratio_,
                )
                basis = dict(
                    path=str(basis_path.relative_to(self.output)), sha256=checksum(basis_path)
                )
                base_spec = dict(
                    rep["spec"],
                    id=name,
                    dimension=data["fit"].shape[1],
                    geometry=rep["geometry"],
                    pca_diagnostics=clean(diagnostic),
                    pca_basis=basis,
                    origin="P0",
                )
                registry.append(base_spec)
                base_rows = [self._fit(name, rep, k, "pca") for k in range(2, 9)]
                scores = pca.transform(data["fit"])
                diagnostic["bss_by_k"] = {}
                for row in base_rows:
                    if row["payloads"]:
                        labels = _npz(self.output / row["payloads"][0]["path"])["fit_labels"]
                        diagnostic["bss_by_k"][str(row["k"])] = sum(
                            np.sum(labels == label)
                            * (scores[labels == label].mean(axis=0) - scores.mean(axis=0)) ** 2
                            for label in np.unique(labels)
                        ).tolist()
                base_spec["pca_diagnostics"] = clean(diagnostic)
                for row in base_rows:
                    metrics.append(
                        dict(
                            row,
                            dimension=data["fit"].shape[1],
                            pc1_history_correlation=diagnostic.get(
                                "pc1_log1p_n_orders_correlation"
                            ),
                        )
                    )
                q = diagnostic["q90"]
                if q is not None and q < data["fit"].shape[1]:
                    variant = name + "__PCA90"
                    transformed = dict(
                        data,
                        fit=pca.transform(data["fit"])[:, :q],
                        eval=pca.transform(data["eval"])[:, :q],
                    )
                    geometry = dict(
                        rep["geometry"],
                        fit_matrix_sha256=sha256(transformed["fit"].tobytes()).hexdigest(),
                        eval_matrix_sha256=sha256(transformed["eval"].tobytes()).hexdigest(),
                        pca=dict(q=q, basis_sha256=basis["sha256"], whiten=False, post_scale=False),
                    )
                    child = dict(
                        data=transformed, spec=dict(rep["spec"], reuse={}), geometry=geometry
                    )
                    registry.append(
                        dict(
                            base_spec,
                            id=variant,
                            origin="PCA90",
                            parent=name,
                            baseline=False,
                            geometry=geometry,
                            dimension=q,
                        )
                    )
                    for k, base_row in zip(range(2, 9), base_rows, strict=True):
                        row = self._fit(variant, child, k, "pca")
                        ari = None
                        if row["payloads"] and base_row["payloads"]:
                            a = _npz(self.output / row["payloads"][0]["path"])["eval_labels"]
                            b = _npz(self.output / base_row["payloads"][0]["path"])["eval_labels"]
                            ari = float(adjusted_rand_score(a, b))
                        metrics.append(dict(row, paired_ari=ari, dimension=q))
            value = dict(
                status="complete",
                binding_sha256=digest(self.binding),
                fit_scope=self.spec["fit_scope"],
                eval_scope=self.spec["eval_scope"],
                representations=registry,
                limitations=["PCA variance is not clustering evidence"],
            )
            save_json(self.output / "representation_registry.json", clean(value))
            _csv(self.output / "pca_metrics.csv", metrics)
            _csv(self.output / "pca_loadings.csv", loadings)
            self._resources()

    def lock(self, selection: Path) -> dict:
        """Freeze an explicit evidence-based maximum-three shortlist before null runs."""
        self._integrity()
        registry_path = self.output / "representation_registry.json"
        if not registry_path.exists():
            raise ValueError("Dependency gate: PCA registry missing")
        registry = json.loads(registry_path.read_text())
        choice = json.loads(selection.read_text())
        names = choice.get("representations", [])
        available = {r["id"]: r for r in registry["representations"]}
        if (
            choice.get("status") != "approved"
            or not choice.get("rationale")
            or choice.get("registry_sha256") != digest(registry)
            or not 1
            <= len(names)
            <= (1 if self.spec.get("representation_mode") == "single_h2" else 3)
            or len(set(names)) != len(names)
            or set(names) - set(available)
            or (
                self.spec.get("representation_mode") != "single_h2"
                and not any(available[n]["baseline"] for n in names)
            )
        ):
            raise ValueError(
                "Invalid lock: approved registry-bound shortlist including baseline required"
            )
        path = self.output / "final_lock.json"
        if path.exists() and json.loads(path.read_text()) != choice:
            raise ValueError("Final representation lock is immutable")
        save_json(path, choice)
        self.budget()
        return choice

    def _locked(self) -> dict:
        path = self.output / "final_lock.json"
        if not path.exists():
            raise ValueError("Dependency gate: final representation lock required")
        lock = json.loads(path.read_text())
        registry = json.loads((self.output / "representation_registry.json").read_text())
        if lock["registry_sha256"] != digest(registry):
            raise ValueError("Registry changed after final lock")
        result = {}
        for item in registry["representations"]:
            if item["id"] not in lock["representations"]:
                continue
            parent = self.reps[item.get("parent", item["id"])]
            data = parent["data"]
            if item["origin"] == "PCA90":
                basis = _npz(_file(self.output, item["pca_basis"]))
                q = item["dimension"]
                projected = {}
                with threadpool_limits(limits=1):
                    for scope in ("fit", "eval"):
                        # Match PCA.transform ordering before slicing; algebraically
                        # equivalent centering changes the canonical matrix bits.
                        scores = data[scope] @ basis["components"].T
                        scores -= basis["mean"] @ basis["components"].T
                        projected[scope] = scores[:, :q]
                data = dict(
                    data,
                    **projected,
                )
                for scope in ("fit", "eval"):
                    if (
                        sha256(data[scope].tobytes()).hexdigest()
                        != item["geometry"][f"{scope}_matrix_sha256"]
                    ):
                        raise ValueError("PCA artifact does not replay canonical matrix exactly")
            result[item["id"]] = dict(spec=item, data=data, geometry=item["geometry"])
        return result

    def tendency(self, pilot: bool = False) -> None:
        """Run shared-ID Hopkins and three VAT seeds only on final locked fit rows."""
        from instacart_mining.evaluation.plan02_tendency import hopkins, vat_ivat
        from instacart_mining.visualization.plan02_report import render_vat

        self._gate()
        reps = self._locked()
        with self._exclusive():
            rows = []
            for name, rep in reps.items():
                x, ids = rep["data"]["fit"], rep["data"]["fit_ids"]
                for seed in self.settings["hopkins_seeds"][: 1 if pilot else None]:

                    def compute(seed=seed, x=x, ids=ids):
                        return dict(
                            hopkins(x, ids, seed, m=self.settings["hopkins_m"]),
                            seed=seed,
                            representation=name,
                        )

                    rows.append(self._checkpoint(f"hopkins_{name}_{seed}", compute))
                for seed in self.settings["vat_seeds"][: 1 if pilot else None]:

                    def compute_vat(seed=seed, x=x, ids=ids):
                        positions = np.random.default_rng(seed).choice(
                            len(x), self.settings["vat_n"], replace=False
                        )
                        order, vat, ivat = vat_ivat(x[positions], ids[positions])
                        render_vat(self.output, name, seed, vat, ivat)
                        payloads = []
                        if seed == self.settings["vat_seeds"][0]:
                            directory = self.output / "vat_ivat"
                            directory.mkdir(exist_ok=True)
                            target = directory / f"{name}_{seed}.npz"
                            _save_npz(target, vat=vat, ivat=ivat, ids=ids[positions][order])
                            payloads = [
                                dict(
                                    path=str(target.relative_to(self.output)),
                                    sha256=checksum(target),
                                )
                            ]
                        return dict(
                            status="complete",
                            representation=name,
                            seed=seed,
                            sampled_ids=ids[positions].tolist(),
                            payloads=payloads,
                            normalization="each matrix 0..own maximum",
                            consistency="visual review required; no automatic cluster count",
                        )

                    self._checkpoint(f"vat_{name}_{seed}", compute_vat)
            _csv(self.output / "hopkins.csv", rows)
            self._resources()
            self.budget()

    def nulls(self, pilot: bool = False) -> None:
        """Run matched real/U/G grids, reusing U fits for Gap; checkpoint every fit."""
        from instacart_mining.evaluation.plan02_tendency import (
            gap_statistics,
            null_draws,
            summarize_null,
        )

        self._gate()
        reps = self._locked()
        if not pilot and not self.toy and not (self.output / "pilot_summary.json").exists():
            raise ValueError("Dependency gate: measured pilot required before null batch")
        if not pilot and not self.toy:
            pilot_record = json.loads((self.output / "pilot_summary.json").read_text())
            if pilot_record.get("status") != "complete" or pilot_record.get(
                "binding_sha256"
            ) != digest(self.binding):
                raise ValueError("Pilot record must match immutable experiment binding")
        with self._exclusive():
            all_rows, gaps, summaries = [], [], []
            for name, rep in reps.items():
                data = rep["data"]
                a = np.random.default_rng(2200).choice(
                    len(data["fit"]), self.settings["sample_fit"], replace=False
                )
                b = np.random.default_rng(2201).choice(
                    len(data["eval"]), self.settings["sample_eval"], replace=False
                )
                sample = dict(
                    data,
                    fit=data["fit"][a],
                    eval=data["eval"][b],
                    fit_ids=data["fit_ids"][a],
                    eval_ids=data["eval_ids"][b],
                    fit_n_orders=data["fit_n_orders"][a],
                    eval_n_orders=data["eval_n_orders"][b],
                    score_positions=np.arange(len(b)),
                )
                _save_npz(
                    self.output / f"{name}_null_sample_ids.npz",
                    fit_ids=sample["fit_ids"],
                    eval_ids=sample["eval_ids"],
                )
                real, null_rows = [], []
                for kind in ("real", "U", "G"):
                    for replicate in range(1 if kind == "real" or pilot else self.settings["B"]):
                        native = sample
                        meta = {}
                        if kind != "real":
                            x, y, meta = null_draws(
                                sample["fit"], len(a), len(b), kind, 2300 + replicate
                            )
                            native = dict(sample, fit=x, eval=y)
                        geometry = dict(
                            rep["geometry"],
                            kind=kind,
                            replicate=replicate,
                            fit_matrix_sha256=sha256(native["fit"].tobytes()).hexdigest(),
                            eval_matrix_sha256=sha256(native["eval"].tobytes()).hexdigest(),
                            fit_ids_sha256=digest(sample["fit_ids"].tolist()),
                            eval_ids_sha256=digest(sample["eval_ids"].tolist()),
                            null_metadata=clean(meta),
                        )
                        child = dict(
                            data=native, spec=dict(rep["spec"], reuse={}), geometry=geometry
                        )
                        for k in range(2 if kind == "G" else 1, 9):
                            row = self._fit(f"{name}_{kind}_{replicate}", child, k, "null")
                            row = dict(
                                row,
                                kind=kind,
                                replicate=replicate,
                                representation=name,
                                silhouette=row.get("silhouette_native"),
                                null_metadata=clean(meta),
                            )
                            (real if kind == "real" else null_rows).append(row)
                for kind in ("U", "G"):
                    selected = [r for r in null_rows if r["kind"] == kind]
                    summaries.append(
                        dict(
                            representation=name,
                            kind=kind,
                            **summarize_null(real, selected, B=self.settings["B"]),
                        )
                    )
                uniform = [r for r in null_rows if r["kind"] == "U"]
                gaps.extend(
                    dict(representation=name, **r)
                    for r in gap_statistics(real, uniform, B=self.settings["B"])
                )
                all_rows.extend(real + null_rows)
            target = self.output / "null_runs.parquet"
            temp = target.with_suffix(".tmp")
            # Nested metadata are JSON strings for a stable, inspectable parquet schema.
            frame = pd.DataFrame(clean(all_rows))
            for column in frame:
                if frame[column].map(lambda v: isinstance(v, (dict, list))).any():
                    frame[column] = frame[column].map(
                        lambda v: json.dumps(v) if isinstance(v, (dict, list)) else v
                    )
            frame.to_parquet(temp, index=False)
            temp.replace(target)
            _csv(self.output / "null_summary.csv", summaries)
            _csv(self.output / "gap_curve.csv", gaps)
            self._resources()
            self.budget()

    def pilot(self) -> dict:
        """Benchmark first tendency seeds and one U/G replicate, reusable by core."""
        self._gate()
        path = self.output / "pilot_summary.json"
        if path.exists():
            result = json.loads(path.read_text())
            if result.get("binding_sha256") != digest(self.binding):
                raise ValueError("Pilot record binding mismatch")
            return result
        ledger = self.output / "null_runs.parquet"
        if ledger.exists() and len(pd.read_parquet(ledger)) > 23 * len(self._locked()):
            raise ValueError("Pilot cannot replace completed core evidence")
        self.tendency(pilot=True)
        self.nulls(pilot=True)
        records = [json.loads(p.read_text()) for p in (self.output / "checkpoints").glob("*.json")]
        fits = [r for r in records if r.get("stage") == "null"]
        seconds = sum(r["seconds"] for r in fits)
        result = dict(
            status="complete",
            measured_null_fits=len(fits),
            measured_fit_seconds=seconds,
            eta_null_fit_seconds=seconds / max(1, len(fits)) * 308 * len(self._locked()),
            peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            caveat="Fit-only projection; scoring, I/O and PCA are separate costs",
            binding_sha256=digest(self.binding),
        )
        save_json(self.output / "pilot_summary.json", result)
        return result

    def _resources(self) -> None:
        rows = [
            dict(
                job=p.stem,
                **{
                    k: v
                    for k, v in json.loads(p.read_text()).items()
                    if k in ("seconds", "peak_rss_kib", "reused", "status", "stage")
                },
            )
            for p in sorted((self.output / "checkpoints").glob("*.json"))
        ]
        _csv(self.output / "resource_log.csv", rows)
        model_rows = [r for r in rows if r.get("stage") in ("pca", "null")]
        save_json(
            self.output / "fit_accounting.json",
            dict(
                clustering_attempts=len(model_rows),
                new_fit_attempts=sum(not r.get("reused", False) for r in model_rows),
                reused_fits=sum(r.get("reused", False) for r in model_rows),
                failed_fits=sum(r.get("status") == "failed" for r in model_rows),
                pca_fits_not_in_clustering_budget=True,
            ),
        )

    def report(self) -> None:
        """Generate isolated factual tables/report and checksummed downstream handoff."""
        from instacart_mining.visualization.plan02_report import generate_report
        from instacart_mining.visualization.plan02_summary import generate_summary

        self._integrity()

        with self._exclusive():
            generate_report(self.output)
            generate_summary(self.output)
            lock = self.output / "final_lock.json"
            required = [
                "hopkins.csv",
                "pca_metrics.csv",
                "pca_loadings.csv",
                "null_runs.parquet",
                "null_summary.csv",
                "gap_curve.csv",
                "resource_log.csv",
            ]
            complete = lock.exists() and all((self.output / p).exists() for p in required)
            if complete:
                n = len(self._locked())
                null = pd.read_parquet(self.output / "null_runs.parquet")
                hop = pd.read_csv(self.output / "hopkins.csv")
                vat = list((self.output / "checkpoints").glob("vat_*.json"))
                expected = n * (8 + self.settings["B"] * 15)
                complete = (
                    len(null) == expected
                    and len(hop) == n * len(self.settings["hopkins_seeds"])
                    and len(vat) == n * len(self.settings["vat_seeds"])
                )
            shortlist = dict(
                status="complete" if complete else "partial",
                toy=self.toy,
                representations=list(self._locked()) if lock.exists() else [],
                representation_specs=[r["spec"] for r in self._locked().values()]
                if lock.exists()
                else [],
                downstream_input_spec=self.spec.get("downstream_input_spec"),
                full_train_refit_required=self.spec["fit_scope"] == "inner_fit",
                registry=dict(
                    path="representation_registry.json",
                    sha256=checksum(self.output / "representation_registry.json"),
                )
                if (self.output / "representation_registry.json").exists()
                else None,
                source_binding=self.binding,
                fit_scope=self.spec["fit_scope"],
                upstream_manifest=dict(path=str(self.upstream), sha256=checksum(self.upstream)),
                eval_scope=self.spec["eval_scope"],
                test_access=False,
                limitations=[
                    "Exploratory null estimates; no proof of natural clusters",
                    "VAT consistency requires human visual assessment",
                    "No preprocessing sensitivity or permutation null",
                ],
            )
            save_json(self.output / "plan03_representation_shortlist.json", shortlist)
            outputs = {
                str(p.relative_to(self.output)): checksum(p)
                for p in sorted(self.output.rglob("*"))
                if p.is_file() and p.name not in (".writer.lock", "plan02_manifest.json")
            }
            save_json(
                self.output / "plan02_manifest.json",
                dict(
                    status=shortlist["status"], toy=self.toy, binding=self.binding, outputs=outputs
                ),
            )


def make_toy(directory: Path) -> Path:
    """Create tiny synthetic-only input fixtures; never access repository customer data."""
    directory.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(88)
    fit = rng.normal(size=(80, 3)) @ np.array([[3.0, 0, 0], [2.9, 0.1, 0], [0, 0, 0.05]])
    evaluation = rng.normal(size=(48, 3)) @ np.array([[3.0, 0, 0], [2.9, 0.1, 0], [0, 0, 0.05]])
    target = directory / "native.npz"
    ids = np.arange(len(fit))
    _save_npz(
        target,
        fit=fit,
        eval=evaluation,
        fit_ids=ids,
        eval_ids=np.arange(1000, 1048),
        fit_n_orders=rng.integers(4, 30, len(fit)),
        eval_n_orders=rng.integers(4, 30, len(evaluation)),
        score_positions=np.arange(36),
    )
    entry = dict(path=target.name, sha256=checksum(target))
    manifest = dict(
        schema_version=1,
        status="complete",
        approved=True,
        toy=True,
        prior_only=True,
        fit_scope="inner_fit",
        eval_scope="inner_screen",
        source_provenance={"synthetic_seed": 88},
        references={"R0": entry},
        representations=[
            dict(
                id="baseline",
                baseline=True,
                columns=["a", "b", "c"],
                matrix=entry,
                rationale="Synthetic fixture only",
                pipeline=dict(
                    transform={"identity": True},
                    scaler={"identity": True},
                    weights=[1, 1, 1],
                    fit_ids_sha256=digest(ids.tolist()),
                    source_sha256=entry["sha256"],
                ),
            )
        ],
    )
    path = directory / "upstream.json"
    save_json(path, manifest)
    return path
