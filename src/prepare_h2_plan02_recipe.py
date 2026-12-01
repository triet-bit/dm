"""Verify frozen H2 row bindings and create a production recipe without model fits."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from instacart_mining.evaluation.plan02_runner import digest
from instacart_mining.features.history_adjusted import H2, transform_adjusted
from instacart_mining.weighting.feature_spaces import FEATURES, group_weights
from plan01b_io import inventory
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]


def prepare(output: Path) -> Path:
    """Replay saved preprocessing to verify IDs, history and all H2 matrix rows."""
    if output.exists():
        raise ValueError("Use a fresh output directory")
    base = ROOT / "artifacts/plan01b_history_adjusted"
    source = ROOT / "artifacts/full12_feature_weighting/tier2/prepared/full_train"
    native = base / "prepared/full_train/H2"
    features_meta = inventory(base / "features")
    meta = inventory(native)
    inventory(source)
    if meta["source_manifest"] != checksum(base / "features/manifest.json"):
        raise ValueError("H2 feature source manifest mismatch")
    if meta["features"] != list(H2):
        raise ValueError("H2 feature order mismatch")
    for seed in (42, 43, 44):
        confirmation = inventory(base / f"runs/full_train_H2_k2_seed{seed}")
        spec = confirmation["spec"]
        if (
            spec["representation"] != "H2"
            or spec["k"] != 2
            or spec["seed"] != seed
            or spec["scope"] != "full_train"
        ):
            raise ValueError("Confirmation protocol mismatch")
    frame = pd.read_parquet(base / "features/customer_features.parquet")
    scaler = joblib.load(native / "scaler.joblib")
    ids = {
        scope: pd.read_csv(source / f"{role}_ids.csv").user_id
        for scope, role in [("fit", "fit"), ("eval", "evaluation"), ("sample", "sample")]
    }
    if set(ids["fit"]) & set(ids["eval"]):
        raise ValueError("Overlapping fit/eval IDs")
    for scope, role in [("fit", "fit"), ("eval", "evaluation")]:
        subset = frame.loc[ids[scope]]
        expected_split = "train" if scope == "fit" else "validation"
        if not subset["split"].eq(expected_split).all():
            raise ValueError("Wrong feature split")
        replay = scaler.transform(transform_adjusted(subset, H2))
        np.testing.assert_allclose(replay, np.load(native / f"{role}.npy"), rtol=0, atol=0)
    positions = pd.Index(ids["eval"]).get_indexer(ids["sample"])
    if len(positions) != 5000 or (positions < 0).any():
        raise ValueError("Invalid metric sample")
    np.testing.assert_array_equal(
        np.load(native / "sample.npy"), np.load(native / "evaluation.npy")[positions]
    )
    output.mkdir(parents=True)

    def descriptor(path: Path) -> dict:
        return dict(path=str(path.resolve()), sha256=checksum(path))

    for scope in ("fit", "eval"):
        pd.DataFrame(
            dict(user_id=ids[scope], n_orders=frame.loc[ids[scope], "n_orders"].to_numpy())
        ).to_csv(output / f"{scope}_ids.csv", index=False)
    fit_hash = digest(ids["fit"].tolist())
    pipeline = dict(
        transform={"log1p": ["mean_basket", "basket_iqr", "expected_distinct_3_orders"]},
        scaler=descriptor(native / "scaler.joblib"),
        weights=[1] * 9,
        fit_ids_sha256=fit_hash,
        source_sha256=checksum(base / "features/manifest.json"),
    )
    references = {}
    for name in ("R0", "R1"):
        weights = (
            [1.0] * len(FEATURES)
            if name == "R0"
            else [group_weights(FEATURES, 1)[f] for f in FEATURES]
        )
        matrices = {}
        for scope, role in [("fit", "fit"), ("eval", "evaluation")]:
            values = np.load(source / f"{role}.npy") * np.asarray(weights)
            target = output / f"{name}_{scope}.npy"
            np.save(target, values)
            matrices[scope] = descriptor(target)
        references[name] = dict(
            **matrices,
            rationale="Frozen Plan01B historical reference",
            pipeline=dict(
                transform={"source_manifest": descriptor(source / "manifest.json")},
                scaler=descriptor(source / "scaler.joblib"),
                weights=weights,
                fit_ids_sha256=fit_hash,
                source_sha256=checksum(source / "manifest.json"),
            ),
        )
    recipe = dict(
        schema_version=1,
        status="complete",
        approved=True,
        prior_only=True,
        representation_mode="single_h2",
        fit_scope="train",
        eval_scope="validation",
        fit_ids=descriptor(output / "fit_ids.csv"),
        eval_ids=descriptor(output / "eval_ids.csv"),
        metric_ids=descriptor(source / "sample_ids.csv"),
        references=references,
        representations=[
            dict(
                id="H2",
                baseline=False,
                columns=list(H2),
                pipeline=pipeline,
                rationale="User-selected history-adjusted representation; observed trade-offs",
                matrix=dict(
                    fit=descriptor(native / "fit.npy"), eval=descriptor(native / "evaluation.npy")
                ),
            )
        ],
    )
    target = output / "recipe.json"
    target.write_text(json.dumps(recipe, indent=2) + "\n")
    (output / "binding_audit.json").write_text(
        json.dumps(
            dict(
                status="complete",
                exact_matrix_replay=True,
                confirmation_seeds=[42, 43, 44],
                n_fit=len(ids["fit"]),
                n_eval=len(ids["eval"]),
                n_sample=len(positions),
                source_manifest=meta,
                feature_status=features_meta["status"],
            ),
            indent=2,
        )
        + "\n"
    )
    return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    print(prepare(parser.parse_args().output.resolve()))
