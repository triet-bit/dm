"""Package approved read-only native NPY matrices for the isolated Plan 02 runner.

Recipe schema: fit_ids/eval_ids are checksummed CSV descriptors with user_id,n_orders;
metric_ids is a descriptor with user_id. Each representation has matrix.fit/matrix.eval
NPY descriptors, ordered columns, pipeline provenance and optional column_indices.
Historical references are independently declared and are never inferred from H2.
Optional representation reuse maps string k to {path, sha256, model_key},
where the supplied runner.model_key binds native fit bytes, IDs, ordered columns,
pipeline and model parameters/library versions. Its NPZ contains centers, fit_labels,
eval_labels, fit_ids and eval_ids. Resources are preserved without granting approval.
Relative source paths resolve beside the recipe. No preprocessing is fitted.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
from hashlib import sha256
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import pairwise_distances_argmin

from instacart_mining.evaluation.plan02_runner import digest, load_inputs, model_key
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]


def _source(base: Path, descriptor: dict[str, Any], output: Path) -> Path:
    path = (base / descriptor["path"]).resolve()
    if output.is_relative_to(path.parent):
        raise ValueError("Output must not be inside an upstream source directory")
    if not path.is_file() or checksum(path) != descriptor["sha256"]:
        raise ValueError(f"Source checksum mismatch or missing file: {path}")
    return path


def _ids(base: Path, descriptor: dict[str, Any], output: Path, history: bool) -> pd.DataFrame:
    columns = ["user_id", "n_orders"] if history else ["user_id"]
    frame = pd.read_csv(_source(base, descriptor, output), usecols=columns)
    ids = frame["user_id"]
    if (
        frame.empty
        or ids.isna().any()
        or not pd.api.types.is_integer_dtype(ids)
        or ids.duplicated().any()
    ):
        raise ValueError("User IDs must be nonempty, unique integers without missing values")
    if history:
        values = frame["n_orders"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError("History must be finite and nonnegative; no imputation")
    return frame


def _matrix(
    base: Path,
    descriptor: dict[str, Any],
    output: Path,
    count: int,
    indices: list[int] | None = None,
) -> np.ndarray:
    values = np.load(_source(base, descriptor, output), mmap_mode="r", allow_pickle=False)
    if not isinstance(values, np.ndarray) or values.ndim != 2 or len(values) != count:
        raise ValueError("Native NPY matrix must be 2D and aligned with ordered CSV user IDs")
    if values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError("Native matrices must be numeric and finite; no imputation")
    if indices is not None:
        if (
            not indices
            or any(type(i) is not int for i in indices)
            or len(set(indices)) != len(indices)
            or min(indices) < 0
            or max(indices) >= values.shape[1]
        ):
            raise ValueError("column_indices must be unique in-range integer positions")
        values = values[:, indices]
    if values.shape[1] == 0:
        raise ValueError("Native matrices must have at least one column")
    return values


def _pipeline(pipeline: dict[str, Any], fit_hash: str, dimension: int) -> None:
    required = ("transform", "scaler", "weights", "fit_ids_sha256", "source_sha256")
    if not isinstance(pipeline, dict) or any(key not in pipeline for key in required):
        raise ValueError("Complete pipeline provenance required")
    if pipeline["fit_ids_sha256"] != fit_hash:
        raise ValueError("Pipeline fit_ids_sha256 does not match ordered fit IDs")
    weights = np.asarray(pipeline["weights"], dtype=float)
    if weights.shape != (dimension,) or not np.isfinite(weights).all():
        raise ValueError("Pipeline weights must be finite and follow selected ordered columns")
    if not pipeline["source_sha256"]:
        raise ValueError("Pipeline source_sha256 must be recorded")


def prepare_inputs(recipe_path: Path, output: Path) -> Path:
    """Validate an approved recipe and publish new native archives and upstream.json."""
    recipe_path, output = Path(recipe_path).resolve(), Path(output).resolve()
    root = (ROOT / "artifacts/compact/plan02/inputs").resolve()
    if not output.is_relative_to(root) or output == root:
        raise ValueError("Production output must be under artifacts/compact/plan02/inputs/<run>")
    if output.exists():
        raise ValueError("Output already exists; no overwrite permitted")
    if output.is_relative_to(recipe_path.parent):
        raise ValueError("Output must not be inside the upstream recipe directory")
    recipe = json.loads(recipe_path.read_text(encoding="utf-8"))
    if recipe.get("status") != "complete" or recipe.get("approved") is not True:
        raise ValueError("Complete, approved recipe required")
    if (
        recipe.get("toy")
        or recipe.get("schema_version") != 1
        or recipe.get("prior_only") is not True
    ):
        raise ValueError("Production prior-only schema_version 1 required")
    if recipe.get("fit_scope") not in ("train", "inner_fit") or recipe.get("eval_scope") not in (
        "validation",
        "inner_screen",
    ):
        raise ValueError("Only train/inner-fit and validation/inner-screen; test is locked")
    base = recipe_path.parent
    fit = _ids(base, recipe["fit_ids"], output, history=True)
    evaluation = _ids(base, recipe["eval_ids"], output, history=True)
    metric = _ids(base, recipe["metric_ids"], output, history=False)
    if np.intersect1d(fit["user_id"], evaluation["user_id"]).size:
        raise ValueError("Fit/eval user IDs overlap")
    positions = pd.Index(evaluation["user_id"]).get_indexer(metric["user_id"])
    if len(positions) < 3 or (positions < 0).any():
        raise ValueError("Metric IDs must be a unique subset of eval IDs with at least 3 users")
    fit_hash = digest(fit["user_id"].tolist())
    definitions = recipe.get("representations", [])
    single_h2 = recipe.get("representation_mode") == "single_h2"
    if not 1 <= len(definitions) <= 3 or (
        not single_h2 and sum(bool(x.get("baseline")) for x in definitions) != 1
    ):
        raise ValueError("Expected 1..3 representations and mode-appropriate anchor")
    if single_h2 and (len(definitions) != 1 or definitions[0].get("id") != "H2"):
        raise ValueError("single_h2 requires exactly one H2 candidate")
    prepared: dict[str, tuple[dict, dict]] = {}
    for item in definitions:
        name = item["id"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or name in prepared:
            raise ValueError("Unsafe or duplicate representation ID")
        columns = item["columns"]
        if (
            not columns
            or len(columns) != len(set(columns))
            or any(not isinstance(column, str) or not column for column in columns)
        ):
            raise ValueError("Ordered columns must be nonempty unique names")
        if not item.get("rationale"):
            raise ValueError("Selection rationale required")
        _pipeline(item["pipeline"], fit_hash, len(columns))
        if item.get("baseline") and any(float(w) != 1 for w in item["pipeline"]["weights"]):
            raise ValueError("Baseline must have W0 unit weights")
        data: dict[str, np.ndarray] = {
            "fit_ids": fit["user_id"].to_numpy(),
            "eval_ids": evaluation["user_id"].to_numpy(),
            "fit_n_orders": fit["n_orders"].to_numpy(dtype=float),
            "eval_n_orders": evaluation["n_orders"].to_numpy(dtype=float),
            "score_positions": positions,
        }
        for scope, frame in (("fit", fit), ("eval", evaluation)):
            data[scope] = _matrix(
                base, item["matrix"][scope], output, len(frame), item.get("column_indices")
            )
            if data[scope].shape[1] != len(columns):
                raise ValueError("Selected matrix dimension must equal ordered columns")
        prepared[name] = (item, data)
    anchor_pair = next((pair for pair in prepared.values() if pair[0].get("baseline")), None)
    baseline_item, baseline = (
        anchor_pair if anchor_pair else (None, next(iter(prepared.values()))[1])
    )
    references: dict[str, np.ndarray] = {}
    ref_specs = recipe.get("references", {})
    if set(ref_specs) - {"R0", "R1"}:
        raise ValueError("Only R0/R1 references permitted")
    for name, reference in ref_specs.items():
        values = _matrix(
            base, reference["eval"], output, len(evaluation), reference.get("column_indices")
        )
        _pipeline(reference.get("pipeline", {}), fit_hash, values.shape[1])
        if not reference.get("rationale"):
            raise ValueError(f"{name} rationale required")
        if "fit" in reference:
            reference_fit = _matrix(
                base, reference["fit"], output, len(fit), reference.get("column_indices")
            )
            if reference_fit.shape[1] != values.shape[1]:
                raise ValueError("Reference fit/eval dimensions disagree")
        if single_h2 and "fit" not in reference:
            raise ValueError(f"{name} requires fit and eval matrices with independent provenance")
        references[name] = values
    reuse_sources: dict[str, dict[str, tuple[dict, Path]]] = {}
    for name, (item, _) in prepared.items():
        reuse_sources[name] = {}
        for k, descriptor in item.get("reuse", {}).items():
            if str(k) not in {str(value) for value in range(2, 9)}:
                raise ValueError("Reuse k must be an integer key from 2 through 8")
            if not isinstance(descriptor.get("model_key"), str):
                raise ValueError("Reuse requires a supplied normalized model_key")
            source = _source(base, descriptor, output)
            reuse_sources[name][str(k)] = (descriptor, source)
    # Sources are checksum-checked before writing; the manifest is published last.
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        key: recipe[key]
        for key in (
            "schema_version",
            "status",
            "approved",
            "prior_only",
            "fit_scope",
            "eval_scope",
        )
    }
    if "representation_mode" in recipe:
        manifest["representation_mode"] = recipe["representation_mode"]
    if "downstream_input_spec" in recipe:
        manifest["downstream_input_spec"] = recipe["downstream_input_spec"]
    if "resources" in recipe:
        manifest["resources"] = recipe["resources"]
    manifest.update(
        source_provenance={
            "recipe_sha256": checksum(recipe_path),
            "recipe": recipe,
            "adapter": "prepare_plan02_inputs",
        },
        representations=[],
        references={},
    )
    entries: dict[str, dict] = {}
    for name, (item, data) in prepared.items():
        target = output / f"{name}_native.npz"
        np.savez_compressed(target, **data)
        entry = {"path": target.name, "sha256": checksum(target)}
        entries[name] = entry
        published = {key: item[key] for key in ("id", "columns", "pipeline", "rationale")}
        published.update(baseline=bool(item.get("baseline")), matrix=entry)
        geometry = {
            "matrix_sha256": entry["sha256"],
            "pipeline": item["pipeline"],
            "fit_matrix_sha256": sha256(data["fit"].tobytes()).hexdigest(),
            "eval_matrix_sha256": sha256(data["eval"].tobytes()).hexdigest(),
            "columns": item["columns"],
            "fit_ids_sha256": digest(data["fit_ids"].tolist()),
            "eval_ids_sha256": digest(data["eval_ids"].tolist()),
        }
        for k, (descriptor, source) in reuse_sources[name].items():
            expected_key = model_key(geometry, int(k))
            if descriptor["model_key"] != expected_key:
                raise ValueError("Reuse normalized model_key mismatch; no silent refit")
            with np.load(source, allow_pickle=False) as archive:
                centers = archive["centers"]
                if (
                    centers.shape != (int(k), len(item["columns"]))
                    or not np.isfinite(centers).all()
                ):
                    raise ValueError("Reuse centers must be finite and match k/geometry")
                for scope in ("fit", "eval"):
                    labels = archive[f"{scope}_labels"]
                    if (
                        not np.array_equal(archive[f"{scope}_ids"], data[f"{scope}_ids"])
                        or labels.shape != (len(data[scope]),)
                        or labels.dtype.kind not in "iu"
                        or not np.array_equal(
                            labels,
                            pairwise_distances_argmin(data[scope], centers),
                        )
                    ):
                        raise ValueError("Reuse IDs or center-label replay mismatch")
            destination = output / "reuse" / f"{name}_k{k}.npz"
            destination.parent.mkdir(exist_ok=True)
            shutil.copyfile(source, destination)
            if checksum(destination) != descriptor["sha256"]:
                raise ValueError("Reuse payload changed while packaging")
            published.setdefault("reuse", {})[k] = {
                "path": str(destination.relative_to(output)),
                "sha256": descriptor["sha256"],
                "model_key": expected_key,
            }
        manifest["representations"].append(published)
    if not single_h2:
        manifest["references"]["R0"] = entries[baseline_item["id"]]
    for name, values in references.items():
        reference = ref_specs[name]
        fit_values = (
            _matrix(base, reference["fit"], output, len(fit), reference.get("column_indices"))
            if "fit" in reference
            else None
        )
        target = output / f"{name}_reference.npz"
        payload = dict(eval=values, eval_ids=baseline["eval_ids"])
        if fit_values is not None:
            payload.update(fit=fit_values, fit_ids=baseline["fit_ids"])
        np.savez_compressed(target, **payload)
        manifest["references"][name] = {
            "path": target.name,
            "sha256": checksum(target),
            "fit_ids_sha256": reference["pipeline"]["fit_ids_sha256"],
            "eval_ids_sha256": digest(baseline["eval_ids"].tolist()),
            "source_sha256": reference["pipeline"]["source_sha256"],
            "pipeline": reference["pipeline"],
            "rationale": reference["rationale"],
        }
    temporary = output / "upstream.tmp.json"
    temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    load_inputs(temporary)
    target = output / "upstream.json"
    temporary.rename(target)
    return target


def main() -> None:
    """Package explicitly approved production inputs; no model jobs are run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    print(prepare_inputs(args.recipe, args.output))


if __name__ == "__main__":
    main()
