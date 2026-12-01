"""Scope-safe Tier2 preparation, frozen-model execution and checkpoint collection."""

from __future__ import annotations

from contextlib import ExitStack
from copy import deepcopy
from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import run_full12_weighting_pilot as numeric
from full12_tier1_engine import digest, load_context, protocol_hash, read_json
from full12_weighting_io import checksum, hash_ids, read_split, read_train_features
from instacart_mining.weighting.feature_spaces import (
    FEATURES,
    group_weights,
    transform_raw_features,
)
from instacart_mining.weighting.tier2_rules import choose_adaptive
from style_experiment_io import save_json

ROOT = Path(__file__).resolve().parents[1]
SELECTION = Path("artifacts/full12_feature_weighting/selection")
OUTPUT = Path("artifacts/full12_feature_weighting/tier2")


def engine_signature(root: Path) -> dict:
    """Bind new artifacts to frozen rules and numerical implementations."""
    rules = read_json(root / SELECTION / "tier2_selection_rules.json")
    for key, path in (
        ("rules_code_sha256", root / "src/instacart_mining/weighting/tier2_rules.py"),
        ("adaptive_manifest_sha256", root / SELECTION / "adaptive_manifest.json"),
    ):
        if checksum(path) != rules[key]:
            raise ValueError(f"Locked selection hash changed: {path}")
    return {
        "engine_sha256": checksum(Path(__file__)),
        "frozen_numeric_protocol_sha256": protocol_hash(root),
        "rules_sha256": checksum(root / SELECTION / "tier2_selection_rules.json"),
        "adaptive_manifest_sha256": checksum(root / SELECTION / "adaptive_manifest.json"),
    }


def verify_inventory(directory: Path, manifest: dict) -> None:
    """Reject missing or corrupt files in a prepared input cache."""
    if manifest.get("status") != "complete" or not manifest.get("outputs"):
        raise ValueError(f"Incomplete prepared cache: {directory}")
    for name, expected in manifest["outputs"].items():
        if checksum(directory / name) != expected:
            raise ValueError(f"Prepared cache hash differs: {directory / name}")


@lru_cache(maxsize=4)
def legacy_ledger(root: Path) -> dict:
    """Read the immutable Tier1 source index once per process."""
    return read_json(root / "artifacts/full12_feature_weighting/tier1/experiment_manifest.json")


def legacy_source(root: Path, run_id: str) -> Path:
    """Resolve pilot/Tier1 provenance from the immutable Tier1 ledger."""
    ledger = legacy_ledger(root)
    match = [row for row in ledger["runs"] if row["run_id"] == run_id]
    if len(match) != 1:
        raise ValueError(f"Legacy run ID not unique: {run_id}")
    return root / match[0]["artifact_directory"]


def read_legacy(root: Path, spec: dict) -> tuple[dict, np.ndarray, Path]:
    """Validate source checkpoints without rewriting their producer signatures."""
    directory = legacy_source(root, spec["run_id"])
    checkpoint = read_json(directory / "checkpoint.json")
    expected = legacy_ledger(root)["signature"]
    if "pilot" in directory.parts:
        audit = read_json(
            root / "artifacts/full12_feature_weighting/tier1/pilot_compatibility.json"
        )
        expected = audit["runs"][spec["run_id"]]["producer_signature"]
    if checkpoint["signature"] != expected:
        raise ValueError("Legacy producer signature differs from its audited source index.")
    row = numeric._load_run_checkpoint(directory, spec, checkpoint["signature"])
    if row is None or not row["converged"]:
        raise ValueError("Only complete converged legacy runs can be reused.")
    return row, np.load(directory / "labels.npy", allow_pickle=False), directory


def resample_memberships(train_ids: pd.Index) -> dict[int, pd.Index]:
    """Generate the ten shared frozen 80% memberships with floor rounding."""
    ordered = train_ids.sort_values().to_numpy()
    count = len(ordered) * 80 // 100
    return {
        seed: pd.Index(np.random.default_rng(seed).permutation(ordered)[:count], name="user_id")
        for seed in range(42, 52)
    }


def write_scope(
    root: Path,
    name: str,
    fit: np.ndarray,
    evaluation: np.ndarray,
    fit_ids: pd.Index,
    eval_ids: pd.Index,
    sample_ids: pd.Index,
    n_orders: np.ndarray,
    scaler: object,
    inputs: dict,
) -> dict:
    """Persist every learned transformation and aligned matrix before model fitting."""
    directory = root / OUTPUT / "prepared" / name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "manifest.json"
    signature = {
        "engine": engine_signature(root),
        "inputs": inputs,
        "fit_ids_sha256": hash_ids(fit_ids),
        "eval_ids_sha256": hash_ids(eval_ids),
        "sample_ids_sha256": hash_ids(sample_ids),
    }
    if path.exists():
        saved = read_json(path)
        if saved["signature"] != signature:
            raise ValueError(f"Prepared scope signature differs: {name}")
        verify_inventory(directory, saved)
        return saved
    positions = eval_ids.get_indexer(sample_ids)
    if (
        not fit_ids.is_unique
        or not eval_ids.is_unique
        or not sample_ids.is_unique
        or (positions < 0).any()
    ):
        raise ValueError("Scope IDs/sample order must be unique and aligned.")
    if len(fit_ids.intersection(eval_ids)):
        raise ValueError("Fit/evaluation customers must be disjoint.")
    for values, count in ((fit, len(fit_ids)), (evaluation, len(eval_ids))):
        if (
            values.shape != (count, 12)
            or values.dtype != np.float64
            or not np.isfinite(values).all()
        ):
            raise ValueError("Prepared scope matrices must be finite float64 Full12.")
    np.save(directory / "fit.npy", fit, allow_pickle=False)
    np.save(directory / "evaluation.npy", evaluation, allow_pickle=False)
    np.save(directory / "sample.npy", evaluation[positions], allow_pickle=False)
    np.save(directory / "n_orders.npy", n_orders, allow_pickle=False)
    for file, ids in (
        ("fit_ids.csv", fit_ids),
        ("evaluation_ids.csv", eval_ids),
        ("sample_ids.csv", sample_ids),
    ):
        pd.DataFrame({"user_id": ids}).to_csv(directory / file, index=False)
    joblib.dump(scaler, directory / "scaler.joblib")
    result = {
        "status": "complete",
        "scope": name,
        "signature": signature,
        "n_fit": len(fit_ids),
        "n_evaluation": len(eval_ids),
        "n_sample": len(sample_ids),
        "evaluation_split": "inner_screen" if name == "inner" else "validation",
        "outputs": {p.name: checksum(p) for p in directory.iterdir() if p.is_file()},
    }
    save_json(path, result)
    return result


def prepare_inner(root: Path, check) -> dict:
    """Revalidate frozen Tier1 inputs and create the independent Tier2 inner scope cache."""
    context = load_context(root)
    check()
    return write_scope(
        root,
        "inner",
        context["matrices"]["fit"],
        context["matrices"]["screen"],
        context["ids"]["fit"],
        context["ids"]["screen"],
        context["ids"]["sample"],
        context["n_orders"],
        joblib.load(context["pilot"] / "inner_scaler.joblib"),
        context["signature"],
    )


def prepare_validation_scopes(root: Path, check) -> None:
    """Cache official-train and all ten resample transformations using no test customers."""
    split = read_split(root / "artifacts/customer_split.csv")
    train_ids = split.index[split.eq("train")]
    eval_ids = split.index[split.eq("validation")]
    source = root / "artifacts/customer_style_features.csv"
    raw = read_train_features(source, train_ids)
    frames = []
    for chunk in pd.read_csv(
        source,
        usecols=["user_id", "split", *FEATURES, "n_orders"],
        float_precision="round_trip",
        chunksize=50_000,
    ):
        frames.append(chunk.loc[chunk.user_id.isin(eval_ids)])
    val = pd.concat(frames).set_index("user_id").loc[eval_ids]
    if not val.index.is_unique or not val["split"].eq("validation").all():
        raise ValueError("Validation raw table has invalid membership.")
    sample_path = root / "artifacts/style_clustering/prepared/sample_validation_ids.csv"
    prepared = read_json(sample_path.parent / "manifest.json")
    if checksum(sample_path) != prepared["outputs"][sample_path.name]:
        raise ValueError("Existing validation scoring sample hash differs.")
    sample_ids = pd.Index(pd.read_csv(sample_path)["user_id"], name="user_id")
    expected = eval_ids[np.random.RandomState(42).permutation(len(eval_ids))[:5000]]
    if not sample_ids.equals(expected):
        raise ValueError("Validation scoring sample order differs from the frozen protocol.")
    transformed = transform_raw_features(raw)
    transformed_val = transform_raw_features(val).to_numpy()
    memberships = resample_memberships(train_ids)
    inner_ids = pd.Index(pd.read_csv(root / OUTPUT / "prepared/inner/fit_ids.csv")["user_id"])
    if not memberships[42].equals(inner_ids):
        raise ValueError("Resample42 must match frozen inner-fit order.")
    inputs = {"raw_sha256": checksum(source), "validation_sample_sha256": checksum(sample_path)}
    for name, ids in [
        ("full_train", train_ids),
        *[(f"resample_{seed}", ids) for seed, ids in memberships.items()],
    ]:
        check()
        cached = root / OUTPUT / "prepared" / name / "manifest.json"
        if cached.exists():
            meta = read_json(cached)
            expected = {
                "engine": engine_signature(root),
                "inputs": inputs,
                "fit_ids_sha256": hash_ids(ids),
                "eval_ids_sha256": hash_ids(eval_ids),
                "sample_ids_sha256": hash_ids(sample_ids),
            }
            if meta["signature"] != expected:
                raise ValueError("Existing scope inputs differ.")
            verify_inventory(cached.parent, meta)
            continue
        values = transformed.loc[ids].to_numpy()
        scaler = StandardScaler().fit(values)
        write_scope(
            root,
            name,
            scaler.transform(values),
            scaler.transform(transformed_val),
            ids,
            eval_ids,
            sample_ids,
            val.n_orders.to_numpy(dtype="float64"),
            scaler,
            inputs,
        )
    save_json(
        root / OUTPUT / "prepared/resampling_memberships.json",
        {
            str(seed): {"ids": ids.tolist(), "sha256": hash_ids(ids)}
            for seed, ids in memberships.items()
        },
    )


def prepare_view(root: Path, scope: str, spec: dict) -> Path:
    """Persist column selection/weights once, with no on-the-fly transformation at fit time."""
    base = root / OUTPUT / "prepared" / scope
    meta = read_json(base / "manifest.json")
    verify_inventory(base, meta)
    geometry = {"features": spec["features"], "weights": spec["weights"]}
    directory = base / "views" / digest(geometry)[:16]
    directory.mkdir(parents=True, exist_ok=True)
    signature = {"scope_manifest_sha256": checksum(base / "manifest.json"), **geometry}
    manifest = directory / "manifest.json"
    if manifest.exists():
        previous = read_json(manifest)
        if previous["signature"] != signature:
            raise ValueError("Weighted view signature differs.")
        verify_inventory(directory, previous)
        return directory
    indices = [FEATURES.index(f) for f in spec["features"]]
    vector = np.asarray([spec["weights"][f] for f in spec["features"]])
    for file in ("fit.npy", "evaluation.npy", "sample.npy"):
        values = np.load(base / file, mmap_mode="r", allow_pickle=False)
        np.save(
            directory / file, np.ascontiguousarray(values[:, indices] * vector), allow_pickle=False
        )
    save_json(
        manifest,
        {
            "status": "complete",
            "signature": signature,
            "outputs": {p.name: checksum(p) for p in directory.glob("*.npy")},
        },
    )
    return directory


def expand_official_runs(root: Path, binding: dict) -> list[dict]:
    """Bind all65 official-scope calls and fixed model/sampling seeds before any fit."""
    runs = []
    for scope, phase, seeds, sampling_seed in [
        ("full_train", "confirmation", [42, 43, 44], None)
    ] + [(f"resample_{s}", "resampling", [42], s) for s in range(42, 52)]:
        base = root / OUTPUT / "prepared" / scope
        meta = read_json(base / "manifest.json")
        for role in binding["shortlist"]:
            for seed in seeds:
                features = role["features"]
                key = {
                    "features_in_order": features,
                    "group_weights": role["weights"],
                    "alpha": role["alpha"],
                    "weight_policy": "rebalanced",
                    "algorithm": role["algorithm"],
                    "k": role["k"],
                    "covariance_type": role["covariance_type"],
                    "model_params": role["model_params"],
                    "seed": seed,
                    "scope": scope,
                    "phase": phase,
                    "scope_signature": meta["signature"],
                    "scope_manifest_sha256": checksum(base / "manifest.json"),
                    "transform": "E3/StandardScaler scope-fit, then selection/weights",
                }
                spec = {
                    **deepcopy(role),
                    "seed": seed,
                    "model_seed": seed,
                    "sampling_seed": sampling_seed,
                    "scope": scope,
                    "phase": phase,
                    "stage": f"Tier2_{phase}",
                    "label": role["slot"],
                    "feature_count": len(features),
                    "groups_present": {},
                    "canonical_key": key,
                    "canonical_key_sha256": digest(key),
                    "run_id": f"run_{digest(key)[:16]}",
                    "feature_set_id": digest({"features": features, "weights": role["weights"]})[
                        :16
                    ],
                    "weight_policy": "rebalanced",
                    "status": "not_run",
                }
                runs.append(spec)
    if len(runs) > 65 or len({s["canonical_key_sha256"] for s in runs}) != len(runs):
        raise ValueError("Official scope expansion violates the65-call cap or duplicates keys.")
    return runs


def new_signature(root: Path, spec: dict) -> dict:
    """Construct a strict per-run scope signature independent of reporting scripts."""
    return {
        "engine": engine_signature(root),
        "scope": spec.get("scope", "inner"),
        "prepared_manifest_sha256": checksum(
            root / OUTPUT / "prepared" / spec.get("scope", "inner") / "manifest.json"
        ),
    }


def collect_run(root: Path, spec: dict) -> tuple[dict, np.ndarray, Path] | None:
    """Read an audited legacy reference or an exact new-scope checkpoint."""
    if spec.get("source_tier1_run_id"):
        return read_legacy(root, spec)
    directory = root / OUTPUT / "runs" / spec["run_id"]
    row = numeric._load_run_checkpoint(directory, spec, new_signature(root, spec))
    if row is None:
        return None
    if not row["converged"]:
        raise ValueError(f"Nonconverged checkpoint requires review: {spec['run_id']}")
    labels = np.load(directory / "labels.npy", allow_pickle=False)
    return row, labels, directory


def aggregate(root: Path, specs: list[dict]) -> list[dict]:
    """Reconcile all completed artifacts, retaining typed nested configuration fields."""
    result = []
    for spec in specs:
        saved = collect_run(root, spec)
        if saved is None:
            continue
        row, _, directory = saved
        result.append(
            {
                **row,
                "scope": spec.get("scope", "inner"),
                "phase": spec.get("phase", "adaptive"),
                "slot": spec.get("slot"),
                "sampling_seed": spec.get("sampling_seed"),
                "model_seed": spec["seed"],
                "candidate_id": spec.get("candidate_aliases", [None])[0],
                "artifact_directory": str(directory.relative_to(root)),
                "artifact_origin": "tier1" if spec.get("source_tier1_run_id") else "tier2",
                "evaluation_split": "inner_screen"
                if spec.get("scope", "inner") == "inner"
                else "validation",
            }
        )
    return result


def bind_shortlist(root: Path, adaptive_rows: list[dict]) -> dict:
    """Apply frozen rules once to all280 outcomes before reading validation results."""
    if len(adaptive_rows) != 280:
        raise ValueError("All280 adaptive configurations must be complete before binding.")
    rules = read_json(root / SELECTION / "tier2_selection_rules.json")
    fixed = rules["fixed_roles"]
    baseline = read_legacy(
        root,
        {
            **fixed["S1"],
            "canonical_key_sha256": read_json(
                legacy_source(root, fixed["S1"]["run_id"]) / "checkpoint.json"
            )["canonical_key_sha256"],
        },
    )[0]
    choice = choose_adaptive(
        pd.json_normalize(adaptive_rows), pd.json_normalize([baseline]).iloc[0], rules["anchor_k"]
    )
    source_specs = read_json(root / SELECTION / "adaptive_manifest.json")["runs"]
    selected = next(s for s in source_specs if s["run_id"] == choice["adaptive_run_id"])
    s4 = {
        key: selected[key]
        for key in (
            "features",
            "weights",
            "alpha",
            "algorithm",
            "k",
            "covariance_type",
            "model_params",
            "run_id",
        )
    }
    s4["slot"] = "S4"
    s5 = deepcopy(s4 if choice["observed_baseline_dominator"] else fixed["S1"])
    s5.update(
        {
            "slot": "S5",
            "algorithm": "GMM",
            "covariance_type": "full",
            "model_params": rules["conditional_roles"]["S5"]["model_params"],
        }
    )
    shortlist = [{**deepcopy(fixed[f"S{i}"]), "slot": f"S{i}"} for i in (1, 2, 3)] + [s4, s5]
    binding = {
        "status": "frozen_before_confirmation",
        "choice": choice,
        "shortlist": shortlist,
        "rules_sha256": checksum(root / SELECTION / "tier2_selection_rules.json"),
        "adaptive_outcome_sha256": digest(adaptive_rows),
    }
    path = root / OUTPUT / "shortlist_binding.json"
    if path.exists() and read_json(path) != binding:
        raise ValueError("Shortlist differs from previously frozen selection.")
    save_json(path, binding)
    return binding


def write_references(root: Path, scope: str, directory: Path) -> dict:
    """Create bounded scope-specific references; only the current scope is retained."""
    if scope == "inner":
        source = root / "artifacts/full12_feature_weighting/pilot/distance_cache"
        previous = read_json(source / "references_manifest.json")
        result = {}
        for name, detail in previous["references"].items():
            path = source / detail["file"]
            if checksum(path) != detail["sha256"]:
                raise ValueError("Frozen inner reference hash differs.")
            result[name] = {"path": str(path), "sha256": detail["sha256"]}
        return result
    directory.mkdir(parents=True, exist_ok=True)
    sample = np.load(root / OUTPUT / "prepared" / scope / "sample.npy", allow_pickle=False)
    references = {}
    for name, alpha in (("R0", 0), ("R1", 1)):
        weights = group_weights(FEATURES, alpha)
        matrix = sample * np.asarray([weights[f] for f in FEATURES])
        path = directory / f"{name}.npy"
        numeric._write_distance_matrix(path, matrix)
        references[name] = {"path": str(path), "sha256": checksum(path)}
    return references


def execute_job(job_path: Path) -> None:
    """Run one preprocessed representation with one native matrix across all k/seeds."""
    job = read_json(job_path)
    root = Path(job["root"])
    if engine_signature(root) != job["engine"]:
        raise ValueError("Worker source/rules changed after job construction.")
    if all(collect_run(root, spec) is not None for spec in job["specs"]):
        save_json(
            job_path.with_suffix(".result.json"),
            {
                "status": "complete",
                "new_fit_calls": 0,
                "native_distance_builds": 0,
            },
        )
        return
    scope = job["scope"]
    base = root / OUTPUT / "prepared" / scope
    scope_manifest = read_json(base / "manifest.json")
    verify_inventory(base, scope_manifest)
    view = Path(job["view_directory"])
    verify_inventory(view, read_json(view / "manifest.json"))
    specs = job["specs"]
    if len({digest({"features": s["features"], "weights": s["weights"]}) for s in specs}) != 1:
        raise ValueError("A job must contain one representation.")
    with ExitStack() as stack:
        stack.enter_context(threadpool_limits(1, user_api="blas"))
        stack.enter_context(threadpool_limits(4, user_api="openmp"))
        matrices = [
            np.load(base / file, mmap_mode="r", allow_pickle=False)
            for file in ("fit.npy", "evaluation.npy", "sample.npy")
        ]
        views = tuple(
            np.load(view / file, mmap_mode="r", allow_pickle=False)
            for file in ("fit.npy", "evaluation.npy", "sample.npy")
        )
        for matrix in [*matrices, *views]:
            stack.push(
                lambda exc_type, exc, tb, mapped=matrix: (
                    mapped._mmap.close() if exc_type is None else None
                )
            )
        eval_ids = pd.Index(pd.read_csv(base / "evaluation_ids.csv")["user_id"])
        sample_ids = pd.Index(pd.read_csv(base / "sample_ids.csv")["user_id"])
        positions = eval_ids.get_indexer(sample_ids)
        references = {"score_positions": positions, "represented_matrices": views}
        reference_bytes = 0
        for name, alpha in (("R0", 0), ("R1", 1)):
            detail = job["references"][name]
            path = Path(detail["path"])
            if checksum(path) != detail["sha256"]:
                raise ValueError("Worker reference checksum differs.")
            distance = np.load(path, mmap_mode="r", allow_pickle=False)
            stack.push(
                lambda exc_type, exc, tb, mapped=distance: (
                    mapped._mmap.close() if exc_type is None else None
                )
            )
            vector = np.asarray(list(group_weights(FEATURES, alpha).values()))
            reference_sample = np.load(
                root / OUTPUT / "prepared" / job["reference_scope"] / "sample.npy",
                mmap_mode="r",
                allow_pickle=False,
            )
            references[name] = {
                "path": path,
                "distance": distance,
                "sample_matrix": reference_sample * vector,
            }
            reference_bytes += path.stat().st_size
        first = specs[0]
        fixed = (
            scope == job["reference_scope"]
            and first["features"] == list(FEATURES)
            and first["alpha"] in (0, 1)
        )
        native_builds = 0
        distance_seconds = 0.0
        active_bytes = reference_bytes
        if not fixed:
            temporary = stack.enter_context(
                TemporaryDirectory(prefix="native-", dir=job["cache_directory"])
            )
            path = Path(temporary) / "native.npy"
            if reference_bytes + len(positions) ** 2 * 8 + 128 > 2 * 1024**3:
                raise MemoryError("Distance cache cap would be exceeded.")
            distance_seconds = numeric._write_distance_matrix(path, views[2])
            native = np.load(path, mmap_mode="r", allow_pickle=False)
            stack.push(
                lambda exc_type, exc, tb, mapped=native: (
                    mapped._mmap.close() if exc_type is None else None
                )
            )
            references["native_override"] = {
                "path": path,
                "distance": native,
                "sha256": checksum(path),
            }
            native_builds = 1
            active_bytes += path.stat().st_size
        tracker = {"max_active_bytes": active_bytes}
        n_orders = np.load(base / "n_orders.npy", allow_pickle=False)
        completed = 0
        for spec in specs:
            saved = collect_run(root, spec)
            if saved is not None:
                continue
            baseline_path = (
                job["baseline_paths"].get(str(spec["seed"]))
                if scope != "inner"
                else (job["baseline_paths"].get(str(spec["k"])))
            )
            if spec.get("slot") == "S1":
                baseline_path = None
            baseline = np.load(baseline_path, allow_pickle=False) if baseline_path else None
            row, _ = numeric._run_one(
                spec,
                {
                    "kmeans": spec["model_params"] if spec["algorithm"] == "KMeans" else None,
                    "gmm": spec["model_params"] if spec["algorithm"] == "GMM" else None,
                },
                *matrices,
                references,
                n_orders,
                baseline,
                root / OUTPUT,
                new_signature(root, spec),
                tracker,
            )
            if not row["converged"]:
                raise ValueError(f"Nonconverged model: {spec['run_id']}")
            completed += 1
        save_json(
            job_path.with_suffix(".result.json"),
            {
                "status": "complete",
                "new_fit_calls": completed,
                "scope": scope,
                "native_distance_builds": native_builds,
                "native_distance_seconds": distance_seconds,
                "active_distance_cache_bytes": active_bytes,
            },
        )
