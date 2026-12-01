"""Prepare, verify resume, or explicitly execute the complete canonical Tier1 matrix."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter, sleep
from unittest.mock import patch

import numpy as np
import pandas as pd

from full12_tier1_engine import (
    PILOT,
    TIER1,
    digest,
    execute_representation,
    load_completed,
    load_context,
    protocol_hash,
    read_json,
    representation_schedule,
    validate_pilot,
)
from full12_weighting_io import checksum
from full12_weighting_manifest import pilot_run_ids
from full12_weighting_runtime import ProcessTreePeak
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]


@contextmanager
def exclusive_runner(output: Path) -> Iterator[None]:
    """Keep two processes from publishing competing Tier1 ledgers or fits."""
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".runner.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("Another Tier1 runner holds the output lock.") from error
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def write_ledger(context: dict, audit: dict, status: str) -> dict:
    """Reconcile durable checkpoints instead of trusting previous in-memory progress."""
    rows = []
    measured = []
    for spec in context["runs"]:
        failure = context["output"] / "runs" / spec["run_id"] / "failure.json"
        saved = None if failure.exists() else load_completed(context, spec, audit)
        reused = spec["run_id"] in audit["runs"]
        if saved is not None:
            measured.append({**saved[0], "artifact_origin": "pilot" if reused else "tier1"})
        rows.append(
            {
                **spec,
                "status": "complete"
                if saved is not None
                else ("failed" if failure.exists() else "pending"),
                "artifact_origin": "pilot" if reused else "tier1",
                "artifact_directory": str((PILOT if reused else TIER1) / "runs" / spec["run_id"]),
            }
        )
    counts = {
        state: sum(row["status"] == state for row in rows)
        for state in ("complete", "failed", "pending")
    }
    manifest = {
        "status": status,
        "signature": context["signature"],
        "canonical_matrix_sha256": digest([r["canonical_key"] for r in rows]),
        "canonical_count": len(rows),
        "candidate_count": 768,
        "deduplicated_count": 8,
        "pilot_reused": len(audit["runs"]),
        "counts": counts,
        "remaining_required": len(rows) - counts["complete"],
        "execution_order": "representation first; Full12 W0 then full groups; every k/covariance",
        "limits": {
            "distance_cache_bytes": 2 * 1024**3,
            "process_tree_ram_fraction": 0.6,
            "time_budget_seconds": 4 * 3600,
            "workers": 1,
        },
        "tier2_started": False,
        "tier3_started": False,
        "test_evaluated": False,
        "runs": rows,
    }
    previous_path = context["output"] / "experiment_manifest.json"
    if previous_path.exists():
        previous = read_json(previous_path)
        if (
            previous["signature"] != manifest["signature"]
            or previous["canonical_matrix_sha256"] != manifest["canonical_matrix_sha256"]
        ):
            raise ValueError("Existing Tier1 ledger has a different numerical protocol or matrix.")
    save_json(previous_path, manifest)
    pd.DataFrame(
        [
            {
                key: row[key]
                for key in (
                    "run_id",
                    "stage",
                    "label",
                    "feature_set_id",
                    "algorithm",
                    "k",
                    "covariance_type",
                    "status",
                    "artifact_origin",
                )
            }
            for row in rows
        ]
    ).to_csv(context["output"] / "fit_ledger.csv", index=False)
    pd.json_normalize(measured).to_csv(context["output"] / "metrics.csv", index=False)
    return manifest


def prepare(context: dict) -> tuple[dict, dict]:
    """Audit pilot reuse without modifying producer checkpoints or their signatures."""
    audit = validate_pilot(context)
    audit_path = context["output"] / "pilot_compatibility.json"
    if audit_path.exists() and read_json(audit_path) != audit:
        previous = read_json(audit_path)
        existing = list((context["output"] / "runs").glob("*/checkpoint.json"))
        old_inputs = {
            key: value
            for key, value in previous["consumer_signature"].items()
            if key != "numerical_protocol_sha256"
        }
        if existing or old_inputs != context["inputs"]:
            raise ValueError("Stored compatibility audit differs after fitting or input change.")
        history = context["output"] / "preparation_history"
        history.mkdir(exist_ok=True)
        save_json(history / f"audit_{digest(previous)}.json", previous)
        ledger_path = context["output"] / "experiment_manifest.json"
        if ledger_path.exists():
            old = read_json(ledger_path)
            expected = digest([r["canonical_key"] for r in context["runs"]])
            if old["canonical_matrix_sha256"] != expected:
                raise ValueError("Cannot revise the locked canonical matrix.")
            save_json(history / f"manifest_{digest(old)}.json", old)
            # No Tier1 fit exists. Preserve the old preparation before revalidating code changes.
            old["signature"] = context["signature"]
            save_json(ledger_path, old)
    save_json(audit_path, audit)
    return audit, write_ledger(context, audit, "prepared")


def verify_resume(context: dict, audit: dict) -> dict:
    """Exercise the real dispatcher for ten pilot runs with both estimator fits forbidden."""
    selected = set(pilot_run_ids(context["runs"]))
    specs = [spec for spec in context["runs"] if spec["canonical_key_sha256"] in selected]
    before = {
        spec["run_id"]: checksum(context["pilot"] / "runs" / spec["run_id"] / "checkpoint.json")
        for spec in specs
    }
    with patch("sklearn.cluster.KMeans.fit", side_effect=AssertionError("Fit is forbidden")):
        with patch(
            "sklearn.mixture.GaussianMixture.fit", side_effect=AssertionError("Fit is forbidden")
        ):
            results = [
                execute_representation(context, group, audit)
                for group in representation_schedule(specs)
            ]
    after = {
        spec["run_id"]: checksum(context["pilot"] / "runs" / spec["run_id"] / "checkpoint.json")
        for spec in specs
    }
    if before != after or sum(row["reused"] for row in results) != 10:
        raise AssertionError("Resume changed a producer checkpoint or did not reuse all ten.")
    result = {
        "status": "passed",
        "signature": context["signature"],
        "pilot_reused": 10,
        "model_fit_calls": sum(row["fitted"] for row in results),
        "native_distance_builds": sum(row["native_distance_builds"] for row in results),
        "both_fit_methods_forbidden": True,
        "producer_checkpoints_unchanged": True,
        "checkpoint_hashes": after,
    }
    save_json(context["output"] / "resume_verification.json", result)
    return result


def worker(job_path: Path) -> None:
    """Execute one representation using parent-validated frozen matrices and job hashes."""
    job = read_json(job_path)
    root = Path(job["root"])
    output = root / TIER1
    manifest = read_json(output / "experiment_manifest.json")
    if (
        manifest["signature"] != job["signature"]
        or protocol_hash(root) != job["signature"]["numerical_protocol_sha256"]
    ):
        raise ValueError("Worker numerical signature differs from parent ledger.")
    matrices = {}
    ids = {}
    for name, file in (
        ("fit", "inner_fit_full12.npy"),
        ("screen", "inner_screen_full12.npy"),
        ("sample", "inner_screen_sample_full12.npy"),
    ):
        path = root / PILOT / file
        if checksum(path) != job["matrix_hashes"][name]:
            raise ValueError("Worker frozen matrix differs from parent validation.")
        matrices[name] = np.load(path, mmap_mode="r", allow_pickle=False)
        id_file = {
            "fit": "inner_fit_ids.csv",
            "screen": "inner_screen_ids.csv",
            "sample": "inner_screen_sample_ids.csv",
        }[name]
        id_path = root / PILOT / id_file
        if checksum(id_path) != job["id_file_hashes"][name]:
            raise ValueError("Worker ID ordering differs from parent validation.")
        ids[name] = pd.Index(pd.read_csv(id_path)["user_id"], name="user_id")
    order_path = output / "inner_screen_n_orders.npy"
    if checksum(order_path) != job["n_orders_sha256"]:
        raise ValueError("Worker context order count changed.")
    context = {
        "root": root,
        "pilot": root / PILOT,
        "output": output,
        "matrices": matrices,
        "ids": ids,
        "positions": ids["screen"].get_indexer(ids["sample"]),
        "runs": manifest["runs"],
        "signature": job["signature"],
        "inputs": job["inputs"],
        "n_orders": np.load(order_path, allow_pickle=False),
    }
    audit = read_json(output / "pilot_compatibility.json")
    specs = [spec for spec in manifest["runs"] if spec["run_id"] in job["run_ids"]]
    expected = sorted(job["run_ids"])
    if sorted(spec["run_id"] for spec in specs) != expected or not specs:
        raise ValueError("Worker run IDs differ from canonical ledger.")
    result = execute_representation(context, specs, audit)
    save_json(job_path.with_suffix(".result.json"), result)


def monitor_worker(
    command: list[str], monitor: ProcessTreePeak, ram_limit: int, deadline: float, log_path: Path
) -> None:
    """Stop a single worker on a sampled process-tree RAM or wall-time limit breach."""
    environment = {
        **os.environ,
        "OMP_NUM_THREADS": "4",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=environment)
        try:
            while process.poll() is None:
                monitor._sample()
                if monitor.peak_rss_bytes > ram_limit:
                    raise MemoryError("Sampled process-tree RSS exceeded 60% system RAM.")
                if perf_counter() > deadline:
                    raise TimeoutError("Four-hour execution budget reached; checkpoints retained.")
                sleep(0.25)
            if process.returncode:
                raise RuntimeError(f"Representation worker failed; inspect {log_path}")
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def run_batch(context: dict, audit: dict, manifest: dict) -> dict:
    """Launch one bounded worker per pending representation and preserve every completed fit."""
    output = context["output"]
    verification = read_json(output / "resume_verification.json")
    if verification["signature"] != context["signature"] or verification["status"] != "passed":
        raise ValueError("Run verify-resume with the current protocol before executing Tier1.")
    if manifest["counts"]["failed"]:
        raise ValueError("Failed runs need an explicit decision before restarting the batch.")
    from run_full12_weighting_pilot import _system_memory

    memory = _system_memory()
    ram_limit = int(memory["MemTotal"] * 0.6)
    pilot_budget = read_json(context["pilot"] / "execution_budget.json")
    measured_peak = pilot_budget["pilot_measurements"]["end_to_end_process_tree_peak_rss_bytes"]
    if memory["MemAvailable"] < measured_peak:
        raise MemoryError("Available memory is below the measured pilot process working set.")
    np.save(output / "inner_screen_n_orders.npy", context["n_orders"], allow_pickle=False)
    matrix_hashes = {
        name: checksum(context["pilot"] / file)
        for name, file in (
            ("fit", "inner_fit_full12.npy"),
            ("screen", "inner_screen_full12.npy"),
            ("sample", "inner_screen_sample_full12.npy"),
        )
    }
    jobs = output / "jobs"
    jobs.mkdir(exist_ok=True)
    started = perf_counter()
    state_path = output / "execution_state.json"
    spent = (
        read_json(state_path).get("cumulative_tier1_execution_seconds", 0)
        if state_path.exists()
        else 0
    )
    pilot_spent = (
        pilot_budget["preflight_measurements"]["stage_timings_seconds"]["total_preflight"]
        + pilot_budget["pilot_measurements"]["total_elapsed_seconds_model_phase"]
    )
    available_seconds = 4 * 3600 - pilot_spent - spent
    if available_seconds <= 0:
        raise TimeoutError("Cumulative four-hour budget exhausted; adjust only after review.")
    monitor = ProcessTreePeak()
    monitor.start()
    status = "running"
    try:
        write_ledger(context, audit, status)
        for group in representation_schedule(context["runs"]):
            if all(load_completed(context, spec, audit) is not None for spec in group):
                continue
            job_path = jobs / f"{group[0]['feature_set_id']}.json"
            save_json(
                job_path,
                {
                    "root": str(context["root"]),
                    "signature": context["signature"],
                    "inputs": context["inputs"],
                    "run_ids": [spec["run_id"] for spec in group],
                    "matrix_hashes": matrix_hashes,
                    "id_file_hashes": {
                        name: checksum(context["pilot"] / file)
                        for name, file in (
                            ("fit", "inner_fit_ids.csv"),
                            ("screen", "inner_screen_ids.csv"),
                            ("sample", "inner_screen_sample_ids.csv"),
                        )
                    },
                    "n_orders_sha256": checksum(output / "inner_screen_n_orders.npy"),
                },
            )
            monitor_worker(
                [sys.executable, str(Path(__file__).resolve()), "--worker-job", str(job_path)],
                monitor,
                ram_limit,
                started + available_seconds,
                job_path.with_suffix(".log"),
            )
            ledger = write_ledger(context, audit, status)
            print(f"Tier1: {ledger['counts']['complete']}/760 complete", flush=True)
        status = "complete"
    except BaseException:
        status = "stopped"
        raise
    finally:
        cache = output / "distance_cache"
        if cache.exists():
            for orphan in cache.glob("native-*"):
                if orphan.is_dir() and not orphan.is_symlink():
                    shutil.rmtree(orphan)
        resource = monitor.stop()
        save_json(
            output / "execution_state.json",
            {
                "status": status,
                "elapsed_seconds": perf_counter() - started,
                "cumulative_tier1_execution_seconds": spent + perf_counter() - started,
                "pilot_execution_seconds": pilot_spent,
                "process_tree_memory": resource,
                "system_memory_at_start": memory,
                "ram_limit_bytes": ram_limit,
                "worker_count": 1,
                "tier2_started": False,
                "tier3_started": False,
                "test_evaluated": False,
            },
        )
        ledger = write_ledger(context, audit, status)
    return ledger


def main() -> None:
    """Default to preparation; fitting requires the explicit run mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("prepare", "verify-resume", "run"), default="prepare")
    parser.add_argument("--worker-job", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job is not None:
        worker(args.worker_job)
        return
    with exclusive_runner(ROOT / TIER1):
        context = load_context(ROOT)
        audit, manifest = prepare(context)
        if args.mode == "verify-resume":
            result = verify_resume(context, audit)
        elif args.mode == "run":
            result = run_batch(context, audit, manifest)
        else:
            result = {
                "canonical_count": manifest["canonical_count"],
                "pilot_reused": manifest["pilot_reused"],
                "remaining_required": manifest["remaining_required"],
            }
        print(json.dumps({key: value for key, value in result.items() if key != "runs"}, indent=2))


if __name__ == "__main__":
    main()
