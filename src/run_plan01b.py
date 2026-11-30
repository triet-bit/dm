"""Staged Plan01B CLI: preflight, cache, pilot, screen, confirm, evaluate; never auto-run."""

from __future__ import annotations

import argparse
import json
import resource
import threading
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, pairwise_distances
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import full12_tier2_engine as legacy
import run_full12_weighting_pilot as numeric
from full12_weighting_io import checksum
from instacart_mining.features.history_adjusted import H1, H2, NEW, OLD, transform_adjusted
from instacart_mining.weighting.feature_spaces import FEATURES, group_weights
from plan01b_io import (
    BASE,
    OUT,
    assert_sources,
    build_features,
    finish,
    ids,
    inventory,
    preflight,
    read,
)
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]
PARAMS = dict(init="k-means++", algorithm="lloyd", n_init=10, max_iter=300, tol=0.0001)


class Budget:
    """Track cumulative stage time and sample process RSS, stopping at stage/fit boundaries."""

    def __init__(self, directory: Path, seconds: float) -> None:
        self.directory, self.seconds = directory, seconds
        path = directory / "runtime.json"
        self.previous = read(path)["elapsed_seconds"] if path.exists() else 0
        self.started, self.peak = perf_counter(), 0
        self.limit = int(numeric._system_memory()["MemTotal"] * 0.60)
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.monitor, daemon=True)

    def monitor(self) -> None:
        """Sample actual process memory; no model or dataset mutation."""
        while not self.stop.wait(0.25):
            self.peak = max(self.peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)

    def check(self) -> None:
        """Reject exhausted time or observed memory budget before further work."""
        self.peak = max(self.peak, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024)
        if self.previous + perf_counter() - self.started > self.seconds:
            raise TimeoutError("Plan01B time budget reached; keep Plan01 results.")
        if self.peak > self.limit:
            raise MemoryError("Observed process RSS exceeded60% system RAM; stop before next job.")

    def __enter__(self) -> Budget:
        self.check()
        self.thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        self.thread.join()
        save_json(
            self.directory / "runtime.json",
            {
                "elapsed_seconds": self.previous + perf_counter() - self.started,
                "peak_rss_bytes": self.peak,
                "ram_limit_bytes": self.limit,
                "budget_seconds": self.seconds,
                "failed": exc[0] is not None,
            },
        )


def prepare(root: Path, scope: str, name: str, frame: pd.DataFrame) -> tuple:
    """Cache scaled H1/H2 matrices before fitting, with disjoint frozen scopes."""
    features = H1 if name == "H1" else H2
    directory = root / OUT / "prepared" / scope / name
    if (directory / "manifest.json").exists():
        inventory(directory)
    else:
        directory.mkdir(parents=True, exist_ok=True)
        fit_ids, eval_ids, sample_ids = (
            ids(root, scope, r) for r in ("fit", "evaluation", "sample")
        )
        if len(fit_ids.intersection(eval_ids)):
            raise ValueError("Overlapping fit/evaluation IDs.")
        positions = eval_ids.get_indexer(sample_ids)
        if (positions < 0).any():
            raise ValueError("Sample outside evaluation scope.")
        x_fit = transform_adjusted(frame.loc[fit_ids], features)
        scaler = StandardScaler().fit(x_fit)
        fit, evaluation = (
            scaler.transform(x_fit),
            scaler.transform(transform_adjusted(frame.loc[eval_ids], features)),
        )
        for filename, values in [
            ("fit", fit),
            ("evaluation", evaluation),
            ("sample", evaluation[positions]),
        ]:
            np.save(directory / f"{filename}.npy", values, allow_pickle=False)
        joblib.dump(scaler, directory / "scaler.joblib")
        if name == "H1":
            source = root / BASE / "tier2/prepared" / scope
            inventory(source)
            columns = [FEATURES.index(f) for f in H1]
            for filename in ("fit", "evaluation", "sample"):
                np.testing.assert_allclose(
                    np.load(directory / f"{filename}.npy"),
                    np.load(source / f"{filename}.npy")[:, columns],
                    rtol=1e-12,
                    atol=1e-12,
                )
        finish(
            directory,
            {
                "features": list(features),
                "scope": scope,
                "source_manifest": checksum(root / OUT / "features/manifest.json"),
            },
        )
    return tuple(
        np.load(directory / f"{n}.npy", mmap_mode="r") for n in ("fit", "evaluation", "sample")
    )


def write_distance(path: Path, values: np.ndarray, check) -> np.ndarray:
    """Build one float64 distance cache in bounded blocks per representation."""
    distance = np.lib.format.open_memmap(
        path, mode="w+", dtype="float64", shape=(len(values), len(values))
    )
    for start in range(0, len(values), 256):
        check()
        distance[start : start + 256] = pairwise_distances(values[start : start + 256], values)
    np.fill_diagonal(distance, 0)
    distance.flush()
    return distance


def baseline_rows(root: Path, scope: str, k: int) -> list[dict]:
    """Resolve old S1/S3/S4 partitions at matching k, without any old refit."""
    binding = read(root / BASE / "tier2/shortlist_binding.json")["shortlist"]
    specs = read(root / BASE / "selection/adaptive_manifest.json")["runs"]
    tier1 = read(root / BASE / "tier1/experiment_manifest.json")["runs"]
    if scope != "inner":
        specs = read(root / BASE / "tier2/official_manifest.json")["runs"]
    rows = []
    for slot in ("S1", "S3", "S4"):
        target = next(s for s in binding if s["slot"] == slot)
        pool = [*specs, *tier1] if scope == "inner" else specs
        matches = [
            s
            for s in pool
            if s["features"] == target["features"]
            and s["k"] == k
            and s["seed"] == 42
            and s["alpha"] == 0
            and s["algorithm"] == "KMeans"
            and (scope == "inner" or s.get("phase") == "confirmation")
        ]
        if not matches:
            continue  # official old controls only exist at k2; do not fit replacements
        row = (
            legacy.read_legacy(root, matches[0])
            if matches[0] in tier1
            else legacy.collect_run(root, matches[0])
        )
        if row is None:
            raise ValueError("Missing compatible old control checkpoint.")
        rows.append({"slot": slot, "metrics": row[0], "labels": row[1]})
    return rows


def fit_one(
    root: Path,
    spec: dict,
    matrices: tuple,
    references: dict,
    frame: pd.DataFrame,
    signature: str,
    check,
) -> dict:
    """Fit at most one declared model, checkpoint atomically via final hash marker."""
    scope, name, k, seed = (spec[f] for f in ("scope", "representation", "k", "seed"))
    directory = root / OUT / "runs" / f"{scope}_{name}_k{k}_seed{seed}"
    if (directory / "manifest.json").exists():
        meta = inventory(directory)
        if meta["signature"] != signature or meta["spec"] != spec:
            raise ValueError("Checkpoint specification changed.")
        return read(directory / "metrics.json")
    check()
    fit, evaluation, sample = matrices
    started = perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = KMeans(n_clusters=k, random_state=seed, **PARAMS).fit(fit)
    fit_seconds = perf_counter() - started
    check()
    labels = model.predict(evaluation)
    eval_ids, sample_ids = ids(root, scope, "evaluation"), ids(root, scope, "sample")
    sampled_labels = labels[eval_ids.get_indexer(sample_ids)]
    row = {
        **spec,
        "n_fit": len(fit),
        "n_evaluation": len(labels),
        "n_scored": len(sample),
        "fit_seconds": fit_seconds,
        "converged": bool(model.n_iter_ < PARAMS["max_iter"]),
        "warnings": [str(w.message) for w in caught],
        "iterations": int(model.n_iter_),
        "cluster_counts": np.bincount(labels, minlength=k).tolist(),
        "history_eta_squared": numeric._history_eta_squared(
            frame.loc[eval_ids, "n_orders"].to_numpy(), labels
        ),
    }
    for space, distance in references.items():
        row[f"silhouette_{space}"] = numeric._silhouette_values(distance, sampled_labels)
    for control in baseline_rows(root, scope, k):
        row[f"ARI_{control['slot']}"] = adjusted_rand_score(control["labels"], labels)
    row["scoring_seconds"] = perf_counter() - started - fit_seconds
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / "model.joblib")
    np.save(directory / "labels.npy", labels, allow_pickle=False)
    save_json(directory / "metrics.json", row)
    finish(directory, {"signature": signature, "spec": spec})
    print(f"Completed {scope}/{name}/k{k}/seed{seed}", flush=True)
    return row


def run_fits(root: Path, specs: list[dict], frame: pd.DataFrame, guard: Budget) -> None:
    """Representation-first bounded fitting with fixed R0/R1 and strict H1 reuse."""
    signature = checksum(root / OUT / "experiment_manifest.json")
    for scope in dict.fromkeys(s["scope"] for s in specs):
        reference = root / BASE / "tier2/prepared" / scope
        inventory(reference)
        r0 = np.load(reference / "sample.npy")
        # Include the retained frozen pilot references in the distance budget.
        retained = sum(
            p.stat().st_size for p in (root / BASE / "pilot/distance_cache").glob("reference_*.npy")
        )
        if 3 * (r0.shape[0] ** 2 * 8 + 128) + retained > 2 * 1024**3:
            raise MemoryError("Distance matrices would exceed2GiB including old references.")
        r1 = r0 * np.array([group_weights(FEATURES, 1)[f] for f in FEATURES])
        with TemporaryDirectory(prefix="plan01b-distances-", dir="/tmp") as temporary:
            temp = Path(temporary)
            references = {
                n: write_distance(temp / f"{n}.npy", v, guard.check)
                for n, v in [("R0", r0), ("R1", r1)]
            }
            for name in dict.fromkeys(s["representation"] for s in specs if s["scope"] == scope):
                matrices = prepare(root, scope, name, frame)
                native = write_distance(temp / "native.npy", matrices[2], guard.check)
                references["native"] = native
                for spec in [
                    s for s in specs if s["scope"] == scope and s["representation"] == name
                ]:
                    candidate = spec.get("reuse_candidate")
                    if candidate:
                        # H1 matrices independently compared with frozen E3 above.
                        old = legacy.collect_run(root, candidate)
                        if old is None:
                            raise ValueError("Reuse candidate incomplete; stop for audit.")
                        model_path = old[2] / "model.joblib"
                        model = joblib.load(model_path)
                        if model.get_params()["random_state"] != 42:
                            raise ValueError("Reuse seed mismatch.")
                        np.testing.assert_array_equal(model.predict(matrices[1]), old[1])
                        save_json(
                            root / OUT / f"reuse_H1_k{spec['k']}.json",
                            {
                                "spec": spec,
                                "status": "verified",
                                "source": str(model_path),
                                "source_sha256": checksum(model_path),
                                "new_fits": 0,
                                "metrics": old[0],
                            },
                        )
                        continue
                    fit_one(root, spec, matrices, references, frame, signature, guard.check)
                references.pop("native")
                native._mmap.close()
            for distance in references.values():
                distance._mmap.close()


def evaluate(root: Path) -> None:
    """Export train correlations, C20 reliability and exact-order conditional profiles."""
    folder = root / OUT / "evaluation"
    folder.mkdir(exist_ok=True)
    frame = pd.read_parquet(root / OUT / "features/customer_features.parquet")
    fitted = frame.loc[ids(root, "inner", "fit")]
    correlations = []
    for feature in (*OLD, *NEW):
        for method in ("spearman", "pearson"):
            correlations.append(
                {
                    "feature": feature,
                    "method": method,
                    "scope": "inner_fit",
                    "n": len(fitted),
                    "correlation": fitted[feature].corr(np.log1p(fitted.n_orders), method=method),
                }
            )
    pd.DataFrame(correlations).to_csv(folder / "history_correlations.csv", index=False)
    prefixes = pd.read_parquet(root / OUT / "features/truncated_history_features.parquet")
    reference = prefixes[prefixes.prefix_orders.eq(20)].set_index("user_id")
    summaries, differences = [], []
    for window in (5, 10, 20):
        subset = (
            prefixes[prefixes.prefix_orders.eq(window)].set_index("user_id").loc[reference.index]
        )
        for feature in (*OLD, *NEW):
            delta = subset[feature] - reference[feature]
            summaries.append(
                {
                    "feature": feature,
                    "prefix": window,
                    "n": len(delta),
                    "spearman": subset[feature].corr(reference[feature], method="spearman"),
                    "median_absolute_difference": delta.abs().median(),
                    "signed_median": delta.median(),
                    "signed_q1": delta.quantile(0.25),
                    "signed_q3": delta.quantile(0.75),
                    "signed_iqr": delta.quantile(0.75) - delta.quantile(0.25),
                }
            )
            differences.append(
                pd.DataFrame(
                    {
                        "user_id": delta.index,
                        "prefix": window,
                        "feature": feature,
                        "signed_difference": delta.values,
                    }
                )
            )
    pd.DataFrame(summaries).to_csv(folder / "prefix_reliability.csv", index=False)
    pd.concat(differences).to_parquet(folder / "prefix_differences.parquet", index=False)
    profiles, compared_controls, comparison = [], set(), []

    def record(
        name: str, scope: str, k: int, seed: int, labels: np.ndarray, metrics: dict, reused: bool
    ) -> None:
        data = frame.loc[ids(root, scope, "evaluation")].copy()
        if len(labels) != len(data):
            raise ValueError("Label/customer order mismatch.")
        data["cluster"] = labels
        groups = data.groupby(["n_orders", "cluster"])
        medians = groups[[*FEATURES, *NEW]].median()
        medians["n"] = groups.size()
        medians["cohort_n"] = (
            data.groupby("n_orders")
            .size()
            .reindex(medians.index.get_level_values("n_orders"))
            .to_numpy()
        )
        medians["within_cohort_share"] = medians.n / medians.cohort_n
        medians = medians.reset_index()
        for column, value in [("representation", name), ("scope", scope), ("k", k), ("seed", seed)]:
            medians[column] = value
        profiles.append(medians)
        result = {
            "representation": name,
            "scope": scope,
            "k": k,
            "seed": seed,
            "reused": reused,
            "cluster_counts": np.bincount(labels, minlength=k).tolist(),
            "history_eta_squared": numeric._history_eta_squared(data.n_orders.to_numpy(), labels),
        }
        result["min_cluster_share"] = min(result["cluster_counts"]) / len(labels)
        for space in ("native", "R0", "R1"):
            source = metrics.get(f"silhouette_{space}", metrics.get(f"scoring_{space}", {}))
            result[f"silhouette_{space}"] = source.get("silhouette_mean")
        for control in baseline_rows(root, scope, k):
            result[f"ARI_{control['slot']}"] = adjusted_rand_score(control["labels"], labels)
        comparison.append(result)

    for marker in (root / OUT / "runs").glob("*/manifest.json"):
        inventory(marker.parent)
        row = read(marker.parent / "metrics.json")
        record(
            row["representation"],
            row["scope"],
            row["k"],
            row["seed"],
            np.load(marker.parent / "labels.npy"),
            row,
            False,
        )
        compared_controls.add((row["scope"], row["k"]))
    for marker in (root / OUT).glob("reuse_H1_k*.json"):
        audit = read(marker)
        spec = audit["spec"]
        old = legacy.collect_run(root, spec["reuse_candidate"])
        if old is None:
            raise ValueError("Previously reused checkpoint disappeared.")
        record("H1", "inner", spec["k"], 42, old[1], old[0], True)
        compared_controls.add(("inner", spec["k"]))
    for scope, k in sorted(compared_controls):
        for control in baseline_rows(root, scope, k):
            record(control["slot"], scope, k, 42, control["labels"], control["metrics"], True)
    if profiles:
        pd.concat(profiles).to_csv(folder / "conditional_profiles_exact_n_orders.csv", index=False)
    pd.DataFrame(comparison).to_csv(folder / "comparison_metrics.csv", index=False)
    finish(
        folder,
        {
            "scope": "train reliability; conditional inner/validation only if fitted",
            "test_used": False,
            "interpretation": "No claim of complete history independence",
        },
    )


def main() -> None:
    """Execute only the explicitly named stage; confirmation requires a frozen explicit choice."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["preflight", "cache", "pilot", "screen", "confirm", "evaluate"]
    )
    parser.add_argument("--candidate", choices=["H1", "H2"])
    parser.add_argument("--k", type=int, choices=range(2, 9))
    parser.add_argument("--budget-seconds", type=float, default=3600)
    args = parser.parse_args()
    directory = ROOT / OUT
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "experiment_manifest.json"
    if args.stage == "preflight":
        if manifest_path.exists():
            raise FileExistsError("Keep existing manifest; do not overwrite.")
        save_json(manifest_path, preflight(ROOT))
        print("Manifest written; no cache generation or fit. Review before cache/pilot.")
        return
    manifest = read(manifest_path)
    assert_sources(ROOT, manifest)
    with (
        Budget(directory, args.budget_seconds) as guard,
        threadpool_limits(1, user_api="blas"),
        threadpool_limits(4, user_api="openmp"),
    ):
        if args.stage == "cache":
            print(json.dumps(build_features(ROOT, manifest, guard.check), indent=2))
            guard.check()
            return
        inventory(directory / "features")
        if args.stage == "evaluate":
            evaluate(ROOT)
            return
        frame = pd.read_parquet(directory / "features/customer_features.parquet")
        specs = manifest["screening"]
        if args.stage == "pilot":
            specs = [s for s in specs if s["representation"] == "H2" and s["k"] == 2]
        if args.stage == "confirm":
            if args.candidate is None or args.k is None:
                parser.error("Confirmation requires --candidate and --k after screening review.")
            # Complete screening is a prerequisite. H1 reuse markers count as completed outcomes.
            for spec in manifest["screening"]:
                if spec["reuse_candidate"]:
                    if not (directory / f"reuse_H1_k{spec['k']}.json").exists():
                        raise ValueError("Screening reuse audit incomplete.")
                else:
                    inventory(
                        directory / "runs" / f"inner_{spec['representation']}_k{spec['k']}_seed42"
                    )
            choice = {"representation": args.candidate, "k": args.k, "seeds": [42, 43, 44]}
            choice_path = directory / "confirmation_choice.json"
            if choice_path.exists() and read(choice_path) != choice:
                raise ValueError("One candidate only: confirmation choice already frozen.")
            save_json(choice_path, choice)
            specs = [
                {
                    "representation": args.candidate,
                    "features": list(H1 if args.candidate == "H1" else H2),
                    "k": args.k,
                    "seed": seed,
                    "scope": "full_train",
                    "weighting": "W0",
                    "reuse_candidate": None,
                }
                for seed in (42, 43, 44)
            ]
        run_fits(ROOT, specs, frame, guard)
        for path, expected in manifest["protected_plan01"].items():
            if checksum(ROOT / path) != expected:
                raise ValueError(f"Protected Plan01 artifact changed: {path}")


if __name__ == "__main__":
    main()
