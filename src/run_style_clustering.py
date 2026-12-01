"""Run and resume the finite 37-fit style comparison using only prepared matrices."""

import argparse
import json
import time
import tomllib
import traceback
from datetime import datetime
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd

from instacart_mining.evaluation.style_clustering import (
    additional_runs,
    fit_style_run,
    grid_runs,
    select_finalists,
)
from instacart_mining.models.style_preprocessing import VARIANTS
from prepare_style_clustering import PREPARED_FILES
from style_experiment_io import checksum, code_checksum, save_json, validated_manifest

ROOT = Path(__file__).resolve().parents[1]
RUN_FILES = {"model.joblib", "labels.npy", "posterior.npz", "scores.npz", "metrics.json"}


def save_run_checkpoint(
    directory: Path,
    signature: dict,
    row: dict,
    model: object,
    labels: np.ndarray,
    posterior: dict,
    scores: dict,
) -> None:
    """Publish all payloads before the checkpoint completion marker."""
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="save-", dir=directory) as temporary:
        tmp = Path(temporary)
        joblib.dump(model, tmp / "model.joblib")
        np.save(tmp / "labels.npy", labels, allow_pickle=False)
        np.savez_compressed(tmp / "posterior.npz", **posterior)
        np.savez_compressed(tmp / "scores.npz", **scores)
        save_json(tmp / "metrics.json", row)
        outputs = {name: checksum(tmp / name) for name in sorted(RUN_FILES)}
        for name in RUN_FILES:
            (tmp / name).replace(directory / name)
        save_json(
            directory / "checkpoint.json",
            {
                "status": "complete",
                "signature": signature,
                "outputs": outputs,
            },
        )


def load_run_checkpoint(directory: Path, signature: dict) -> dict | None:
    """Return a validated recorded attempt, without invoking a fit or transformation."""
    path = directory / "checkpoint.json"
    if not path.exists():
        return None
    manifest = validated_manifest(path, RUN_FILES)
    if manifest["signature"] != signature:
        raise ValueError(f"Run cache differs from inputs/code/config: {directory}")
    return json.loads((directory / "metrics.json").read_text())


class Experiment:
    """Load persisted numeric matrices once and execute checkpointed model specifications."""

    def __init__(self, root: Path, artifacts: Path, settings: dict) -> None:
        self.root, self.artifacts, self.settings = root, artifacts, settings
        self.output = artifacts / "style_clustering"
        self.prepared = self.output / "prepared"
        manifest = validated_manifest(self.prepared / "manifest.json", PREPARED_FILES)
        for name, digest in manifest["signature"]["sources"].items():
            if checksum(root / name) != digest:
                raise ValueError("Prepared cache source has changed.")
        self.ids = {
            split: pd.Index(
                pd.read_csv(self.prepared / f"{split}_ids.csv")["user_id"], name="user_id"
            )
            for split in ("train", "validation")
        }
        sample = pd.Index(pd.read_csv(self.prepared / "sample_validation_ids.csv")["user_id"])
        self.positions = self.ids["validation"].get_indexer(sample)
        if (self.positions < 0).any() or not sample.is_unique:
            raise ValueError("Validation reference IDs must be unique and present.")
        self.matrices = {
            (variant, split): np.load(self.prepared / f"{variant}_{split}.npy", mmap_mode="r")
            for variant in VARIANTS
            for split in ("train", "validation")
        }
        for (variant, split), matrix in self.matrices.items():
            if matrix.shape != (len(self.ids[split]), len(VARIANTS[variant])):
                raise ValueError("Prepared matrix dimensions disagree with IDs/features.")
        self.distances = {
            v: np.load(self.prepared / f"reference_{v}.npy", mmap_mode="r") for v in VARIANTS
        }
        self.reference = self.matrices["full", "validation"][self.positions]
        raw = pd.read_csv(
            artifacts / "customer_style_features.csv",
            index_col="user_id",
            usecols=["user_id", "n_orders"],
        )
        self.n_orders = raw.loc[self.ids["validation"], "n_orders"].to_numpy()
        self.signature = {
            "prepared_manifest": checksum(self.prepared / "manifest.json"),
            "settings": settings,
            "versions": {n: version(n) for n in ("numpy", "scikit-learn", "joblib")},
            "code_hash": code_checksum(
                [
                    Path(__file__),
                    ROOT / "src/instacart_mining/evaluation/style_clustering.py",
                    ROOT / "src/instacart_mining/evaluation/gmm_comparison.py",
                    ROOT / "src/style_experiment_io.py",
                ]
            ),
        }

    def run(self, spec: dict) -> dict:
        """Reuse a valid attempt or fit exactly one cached-input model and checkpoint it."""
        directory = self.output / "runs" / spec["id"]
        signature = {**self.signature, "spec": spec}
        saved = load_run_checkpoint(directory, signature)
        if saved is not None:
            print(f"Reused {spec['id']}", flush=True)
            return saved
        print(
            f"Fitting {spec['id']} from cached {len(spec['features'])}-column matrices", flush=True
        )
        try:
            model, row, labels, posterior, scores = fit_style_run(
                spec,
                self.matrices[spec["variant"], "train"],
                self.matrices[spec["variant"], "validation"],
                self.positions,
                self.distances,
                self.reference,
                self.n_orders,
                self.settings,
            )
        except Exception as error:
            row = {
                **spec,
                "status": "failed",
                "converged": False,
                "silhouette": None,
                "error": str(error),
                "traceback": traceback.format_exc(),
            }
            model, labels, posterior, scores = None, np.array([], dtype="int64"), {}, {}
        save_run_checkpoint(directory, signature, row, model, labels, posterior, scores)
        stamp = datetime.now(ZoneInfo("Asia/Ho_Chi_Minh")).isoformat()
        with (self.output / "notes.txt").open("a") as handle:
            handle.write(
                f"{stamp} {spec['id']} {row['status']} "
                f"silhouette={row.get('silhouette')} fit_seconds={row.get('fit_seconds')}\n"
            )
        print(
            f"Saved {spec['id']}: S={row.get('silhouette')}, "
            f"fit={row.get('fit_seconds')}s, converged={row.get('converged')}",
            flush=True,
        )
        return row

    def pilot(self) -> dict:
        """Time three authorized k8 grid fits and project a conservative finite budget."""
        specs = [r for r in grid_runs() if r["k"] == 8]
        rows = [self.run(spec) for spec in specs]
        if any(r["status"] != "complete" for r in rows):
            raise ValueError("A pilot failed; inspect its saved error before continuing.")
        costs = [r["fit_seconds"] + r["evaluation_seconds"] for r in rows]
        estimate = 1.25 * (
            15 * costs[0] + 7 * costs[1] + 7 * costs[2] + 8 * max(costs[1], costs[2])
        )
        report = {
            "status": "complete",
            "signature": self.signature,
            "pilot_runs": rows,
            "projected_37_run_seconds": estimate,
            "assumption": "1.25*(7 runs per grid family +8 finalist/repeat runs per algorithm), "
            "using observed k8 costs; an estimate, not a runtime guarantee",
        }
        save_json(self.output / "benchmark.json", report)
        print(f"Projected total37 budget: {estimate / 60:.1f} minutes", flush=True)
        return report

    def run_all(self, allow_long_run: bool = False) -> dict:
        """Complete21 grid plus16 frozen finalist fits, preserving every recorded outcome."""
        start = time.perf_counter()
        benchmark = self.pilot()
        if benchmark["projected_37_run_seconds"] > 1800 and not allow_long_run:
            raise ValueError(
                "Projected >30 minutes; user budget approval is required before --allow-long-run."
            )
        rows = []
        for spec in grid_runs():
            if time.perf_counter() - start > 1800 and not allow_long_run:
                raise ValueError("Reached 30-minute runtime gate; resume needs budget approval.")
            rows.append(self.run(spec))
            save_json(self.output / "progress.json", {"results": rows, "signature": self.signature})
        chosen = select_finalists(rows)
        for spec in additional_runs(chosen):
            if time.perf_counter() - start > 1800 and not allow_long_run:
                raise ValueError(
                    "Reached30-minute runtime gate; checkpoints saved for approved resume."
                )
            rows.append(self.run(spec))
            save_json(self.output / "progress.json", {"results": rows, "signature": self.signature})
        if len(rows) != 37 or len({r["id"] for r in rows}) != 37:
            raise ValueError("The finite experiment must contain exactly37 unique run IDs.")
        summary = {
            "status": "complete"
            if all(r["status"] == "complete" for r in rows)
            else "has_failures",
            "signature": self.signature,
            "expected_fits": 37,
            "results": rows,
            "selected": {algorithm: r["id"] for algorithm, r in chosen.items()},
            "selection": "max finite converged full12 validation Silhouette at seed42; "
            "exact ties prefer smaller k then tied",
            "test_evaluated": False,
            "fit_split": "train",
            "evaluation_split": "validation",
            "sample_size": len(self.positions),
            "split_rows": {s: len(ids) for s, ids in self.ids.items()},
            "reference_spaces": {
                "main": "full12",
                "A1": "common11 excluding distinct_products",
                "A2": "common10 excluding two concentration features",
            },
            "elapsed_this_invocation_seconds": time.perf_counter() - start,
            "total_recorded_fit_seconds": sum(r.get("fit_seconds", 0) for r in rows),
        }
        save_json(self.output / "summary.json", summary)
        flat = [{k: v for k, v in r.items() if not isinstance(v, (list, dict))} for r in rows]
        pd.DataFrame(flat).to_csv(self.output / "metrics.csv", index=False)
        print(f"Finished {len(rows)} recorded attempts; {summary['status']}", flush=True)
        return summary


def main() -> None:
    """Benchmark or finish the approved finite grid; never prepare or transform on the fly."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("pilot", "all"), default="all")
    parser.add_argument("--allow-long-run", action="store_true")
    args = parser.parse_args()
    config = tomllib.loads((ROOT / "config/project.toml").read_text())
    km = config["clustering"]["kmeans"]
    gmm = config["clustering"]["gmm"]
    settings = {
        "kmeans": {"n_init": km["n_init"], "init": "k-means++", "algorithm": "lloyd"},
        "gmm": {k: gmm[k] for k in ("n_init", "max_iter", "tol", "reg_covar")},
    }
    settings["gmm"]["init_params"] = "kmeans"
    experiment = Experiment(ROOT, ROOT / config["paths"]["artifacts_dir"], settings)
    if args.phase == "pilot":
        experiment.pilot()
    else:
        experiment.run_all(args.allow_long_run)


if __name__ == "__main__":
    main()
