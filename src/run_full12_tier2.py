"""Run the locked Tier2 workflow with bounded workers and strict checkpoint resume."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

import pandas as pd

import full12_tier2_engine as engine
import run_full12_weighting_pilot as numeric
from full12_tier1_engine import digest, read_json
from full12_weighting_io import checksum
from full12_weighting_runtime import ProcessTreePeak
from run_full12_weighting_tier1 import exclusive_runner, monitor_worker
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / engine.OUTPUT


class Guard:
    """Track cumulative execution, sampled process-tree RSS and retained distance cache."""

    def __init__(self) -> None:
        self.started = perf_counter()
        self.prior = read_json(ROOT / engine.SELECTION / "tier2_execution_estimate.json")[
            "measured_prior_execution_seconds"
        ]
        state = OUT / "execution_state.json"
        self.previous = read_json(state).get("tier2_elapsed_seconds", 0) if state.exists() else 0
        self.memory = numeric._system_memory()
        self.ram_limit = int(self.memory["MemTotal"] * 0.6)
        self.deadline = self.started + 14400 - self.prior - self.previous
        self.monitor = ProcessTreePeak()
        self.monitor.start()
        self.peak_cache = 0
        self.cache_context = TemporaryDirectory(prefix="instacart-tier2-distance-", dir="/tmp")
        self.cache_directory = Path(self.cache_context.name)

    def check(self) -> None:
        """Enforce budgets before and after bounded preparation operations."""
        self.monitor._sample()
        if self.monitor.peak_rss_bytes > self.ram_limit:
            raise MemoryError("Process-tree RSS exceeded60% of total RAM.")
        if perf_counter() > self.deadline:
            raise TimeoutError("Cumulative four-hour execution budget exhausted.")
        pilot = ROOT / "artifacts/full12_feature_weighting/pilot/distance_cache"
        files = list(pilot.glob("reference_*.npy")) + list(self.cache_directory.rglob("*.npy"))
        amount = sum(p.stat().st_size for p in files if p.exists())
        self.peak_cache = max(self.peak_cache, amount)
        if amount > 2 * 1024**3:
            raise MemoryError("Retained distance cache exceeded2GiB.")

    def finish(self, status: str, phase: str) -> None:
        """Publish a resource ledger without changing any model producer artifact."""
        memory = self.monitor.stop()
        save_json(
            OUT / "execution_state.json",
            {
                "status": status,
                "phase": phase,
                "prior_execution_seconds": self.prior,
                "tier2_elapsed_seconds": self.previous + perf_counter() - self.started,
                "system_memory_at_start": self.memory,
                "process_tree_memory": memory,
                "peak_retained_distance_cache_bytes": self.peak_cache,
                "RAM_limit_bytes": self.ram_limit,
                "distance_cache_limit_bytes": 2 * 1024**3,
                "test_evaluated": False,
                "tier3_started": False,
            },
        )


def source_schedule() -> list[dict]:
    """Read all280 exact adaptive keys; never reconstruct them from Tier1 variants."""
    source = read_json(ROOT / engine.SELECTION / "adaptive_manifest.json")
    if source["unique_adaptive_configurations"] != 280:
        raise ValueError("Locked adaptive schedule must contain280 configurations.")
    return source["runs"]


def write_progress(specs: list[dict], phase: str) -> list[dict]:
    """Reconcile all completed artifacts instead of losing earlier rows on resume."""
    rows = engine.aggregate(ROOT, specs)
    pd.json_normalize(rows).to_csv(OUT / f"{phase}_metrics.csv", index=False)
    save_json(OUT / f"{phase}_metrics.json", {"rows": rows})
    save_json(
        OUT / f"{phase}_ledger.json",
        {
            "phase": phase,
            "expected": len(specs),
            "complete": len(rows),
            "pending": len(specs) - len(rows),
            "reused_tier1": sum(bool(s.get("source_tier1_run_id")) for s in specs),
            "canonical_keys": [s["canonical_key_sha256"] for s in specs],
        },
    )
    return rows


def groups(specs: list[dict]) -> list[list[dict]]:
    """Group actual weighted geometry and execute S1 first."""
    result = {}
    for spec in specs:
        key = digest({"features": spec["features"], "weights": spec["weights"]})
        result.setdefault(key, []).append(spec)
    ordered = sorted(
        result.values(),
        key=lambda g: (
            not any(s.get("slot") == "S1" for s in g),
            min(s.get("slot", "") for s in g),
            g[0]["run_id"],
        ),
    )
    return [
        sorted(
            group, key=lambda s: (s.get("slot") != "S1", s["algorithm"] == "GMM", s["k"], s["seed"])
        )
        for group in ordered
    ]


def baseline_paths(specs: list[dict], scope: str) -> dict:
    """Resolve baselines in the correct source scope, including pilot k3."""
    if scope == "inner":
        return {
            str(s["k"]): str(engine.legacy_source(ROOT, s["run_id"]) / "labels.npy")
            for s in engine.legacy_ledger(ROOT)["runs"]
            if s["algorithm"] == "KMeans" and s["label"] == "Full12_W0"
        }
    return {
        str(s["seed"]): str(OUT / "runs" / s["run_id"] / "labels.npy")
        for s in specs
        if s.get("slot") == "S1"
    }


def run_scope(specs: list[dict], scope: str, references: dict, guard: Guard, phase: str) -> None:
    """Cache every needed view, then launch one bounded child per representation."""
    scope_groups = groups(specs)
    view_paths = {}
    for group in scope_groups:
        guard.check()
        if any(engine.collect_run(ROOT, spec) is None for spec in group):
            view_paths[group[0]["run_id"]] = engine.prepare_view(ROOT, scope, group[0])
    baseline = baseline_paths(specs, scope)
    jobs, cache = OUT / "jobs", guard.cache_directory
    jobs.mkdir(exist_ok=True)
    cache.mkdir(exist_ok=True)
    for group in scope_groups:
        guard.check()
        if all(engine.collect_run(ROOT, spec) is not None for spec in group):
            continue
        job_path = jobs / f"{scope}_{digest([s['run_id'] for s in group])[:16]}.json"
        save_json(
            job_path,
            {
                "root": str(ROOT),
                "engine": engine.engine_signature(ROOT),
                "scope": scope,
                "reference_scope": "inner" if scope == "inner" else "full_train",
                "specs": group,
                "view_directory": str(view_paths[group[0]["run_id"]]),
                "references": references,
                "baseline_paths": baseline,
                "cache_directory": str(cache),
            },
        )
        if guard.peak_cache + 200_000_128 > 2 * 1024**3:
            raise MemoryError("Native allocation would exceed2GiB.")
        monitor_worker(
            [sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_path)],
            guard.monitor,
            guard.ram_limit,
            guard.deadline,
            job_path.with_suffix(".log"),
        )
        result = read_json(job_path.with_suffix(".result.json"))
        retained_pilot_bytes = 0
        if scope != "inner":
            pilot = ROOT / "artifacts/full12_feature_weighting/pilot/distance_cache"
            retained_pilot_bytes = sum(
                path.stat().st_size for path in pilot.glob("reference_*.npy")
            )
        guard.peak_cache = max(
            guard.peak_cache,
            result.get("active_distance_cache_bytes", 0) + retained_pilot_bytes,
        )
        guard.check()
        rows = write_progress(specs, phase)
        print(f"{phase}/{scope}: {len(rows)}/{len(specs)} checkpoint-backed", flush=True)


def verify_resume() -> None:
    """Exercise completed worker jobs with both fits forbidden and no new native cache."""
    adaptive = source_schedule()
    official = read_json(OUT / "official_manifest.json")["runs"]
    if len(engine.aggregate(ROOT, adaptive)) != 280 or len(engine.aggregate(ROOT, official)) != 65:
        raise ValueError("All280 adaptive and65 official calls must be complete.")
    paths = list((OUT / "runs").glob("*/checkpoint.json"))
    before = {str(p): checksum(p) for p in paths}
    results = []
    with TemporaryDirectory(prefix="tier2-resume-") as temporary:
        with patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError("Unexpected refit")):
            with patch(
                "sklearn.mixture.GaussianMixture.fit",
                side_effect=AssertionError("Unexpected refit"),
            ):
                for source in (OUT / "jobs").glob("*.json"):
                    if source.name.endswith(".result.json"):
                        continue
                    path = Path(temporary) / source.name
                    save_json(path, read_json(source))
                    engine.execute_job(path)
                    results.append(read_json(path.with_suffix(".result.json")))
    if before != {str(p): checksum(p) for p in paths}:
        raise AssertionError("Resume changed producer checkpoints.")
    if any(r["new_fit_calls"] or r["native_distance_builds"] for r in results):
        raise AssertionError("Resume fitted or rebuilt a native matrix.")
    save_json(
        OUT / "resume_verification.json",
        {
            "status": "passed",
            "jobs_verified": len(results),
            "model_fit_calls": 0,
            "native_distance_builds": 0,
            "producer_checkpoints_unchanged": True,
            "both_fit_methods_forbidden": True,
            "adaptive_complete": 280,
            "official_complete": 65,
        },
    )


def main() -> None:
    """Preparation is default; explicit run mode executes all frozen stages."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "run", "verify-resume"], default="prepare")
    parser.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        engine.execute_job(args.worker_job)
        return
    with exclusive_runner(OUT):
        if args.mode == "verify-resume":
            verify_resume()
            print("Tier2 resume verified with both fits forbidden.")
            return
        guard, phase, status = Guard(), "preparation", "running"
        try:
            guard.check()
            signature = engine.engine_signature(ROOT)
            source = read_json(ROOT / engine.SELECTION / "adaptive_manifest.json")
            engine.prepare_inner(ROOT, guard.check)
            specs = source_schedule()
            save_json(
                OUT / "experiment_manifest.json",
                {
                    "status": "prepared",
                    "engine": signature,
                    "adaptive": source,
                    "new_fit_ceiling": 317,
                    "nominal_ceiling": 345,
                    "test_evaluated": False,
                    "tier3_started": False,
                },
            )
            for group in groups(specs):
                if any(engine.collect_run(ROOT, s) is None for s in group):
                    engine.prepare_view(ROOT, "inner", group[0])
                    guard.check()
            if args.mode == "prepare":
                status = "prepared"
                print("Prepared adaptive caches; no clustering model fitted.")
                return
            phase = "adaptive"
            inner_refs = engine.write_references(ROOT, "inner", guard.cache_directory)
            run_scope(specs, "inner", inner_refs, guard, "adaptive")
            binding = engine.bind_shortlist(ROOT, write_progress(specs, "adaptive"))
            inner_views = OUT / "prepared/inner/views"
            if inner_views.exists():
                shutil.rmtree(inner_views)
            phase = "official_preparation"
            engine.prepare_validation_scopes(ROOT, guard.check)
            official = engine.expand_official_runs(ROOT, binding)
            path = OUT / "official_manifest.json"
            value = {
                "status": "frozen_before_confirmation",
                "runs": official,
                "shortlist_sha256": checksum(OUT / "shortlist_binding.json"),
            }
            if path.exists() and read_json(path) != value:
                raise ValueError("Official canonical matrix changed after freezing.")
            save_json(path, value)
            scopes = list(dict.fromkeys(spec["scope"] for spec in official))
            for scope in scopes:
                for group in groups([s for s in official if s["scope"] == scope]):
                    if any(engine.collect_run(ROOT, s) is None for s in group):
                        engine.prepare_view(ROOT, scope, group[0])
                    guard.check()
            refs = engine.write_references(ROOT, "full_train", guard.cache_directory / "full_train")
            for scope in scopes:
                phase = "confirmation" if scope == "full_train" else "resampling"
                run_scope([s for s in official if s["scope"] == scope], scope, refs, guard, phase)
                write_progress(official, "official")
                views = OUT / "prepared" / scope / "views"
                if views.exists():
                    shutil.rmtree(views)
            rows = write_progress(official, "official")
            for name in ("confirmation", "resampling"):
                pd.json_normalize([r for r in rows if r["phase"] == name]).to_csv(
                    OUT / f"{name}_metrics.csv", index=False
                )
            if len(rows) != 65:
                raise ValueError("Official calls incomplete.")
            verify_resume()
            status = "complete"
            completed = read_json(OUT / "experiment_manifest.json")
            completed.update(
                {
                    "status": status,
                    "adaptive_complete": 280,
                    "official_complete": 65,
                    "new_fit_count": 317,
                    "reused_tier1": 28,
                    "confirmation_complete": 15,
                    "resampling_complete": 50,
                }
            )
            save_json(OUT / "experiment_manifest.json", completed)
            print("Tier2 complete:280 adaptive,15 confirmation,50 resampling;317 new fits.")
        except BaseException:
            status = "stopped"
            raise
        finally:
            guard.finish(status, phase)
            guard.cache_context.cleanup()


if __name__ == "__main__":
    main()
