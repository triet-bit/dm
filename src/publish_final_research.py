"""Publish held-out comparisons and a checksum-bound inference bundle without fits."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from threadpoolctl import threadpool_limits

from final_bundle_inference import predict_features, predict_history
from instacart_mining.evaluation.compact_models import load_bundle
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/single/final_stage_v1"
VAL = ROOT / "artifacts/single/plan05/h2_business_validation_v2/validation_final"
MID = "7160953fa21a872f5bd7fd01c002308f73c335adb406ea7a3cd8b8f139575bd7"


def publish() -> None:
    """Compare existing validation/test artifacts; package original frozen state."""
    test = OUT / "test_results"
    meta = json.loads((test / "plan05_manifest.json").read_text())
    if (
        meta["status"] != "complete"
        or len(meta["models"]) != 1
        or meta["models"][0]["model_id"] != MID
    ):
        raise ValueError("Completed single-model test required")
    for n, h in meta["artifact_hashes"].items():
        if checksum(test / n) != h:
            raise ValueError("Test artifact integrity mismatch")
    directory = next(test.glob("model_*"))
    prediction = pd.read_parquet(directory / "predictions.parquet")
    prediction.to_parquet(OUT / "test_predictions.parquet", index=False)
    for name in (
        "internal_metrics",
        "cluster_sizes",
        "customer_profiles",
        "future_pairwise",
        "future_by_cluster",
        "cohort_eligibility",
    ):
        val = pd.read_csv(VAL / (name + ".csv"))
        if "model_id" in val:
            val = val.loc[val.model_id.eq(MID)]
        tst = pd.read_csv(test / (name + ".csv"))
        pd.concat(
            [val.assign(population="validation"), tst.assign(population="test")], ignore_index=True
        ).to_csv(OUT / (name + "_validation_vs_test.csv"), index=False)
    val_posterior = pd.read_csv(ROOT / "artifacts/single/plan03a/run/gmm_posterior_summary.csv")
    val_posterior = val_posterior.loc[val_posterior.model_id.eq(MID)]
    test_posterior = pd.read_csv(directory / "posterior_diagnostics.csv")
    pd.concat(
        [val_posterior.assign(population="validation"), test_posterior.assign(population="test")]
    ).to_csv(OUT / "posterior_validation_vs_test.csv", index=False)
    bundle = OUT / "inference_bundle"
    bundle.mkdir(exist_ok=True)
    checkpoint = Path(meta["models"][0]["run_path"])
    shutil.copyfile(checkpoint, bundle / "model.joblib")
    model = joblib.load(checkpoint)
    representation = model["pipeline"].spec
    (bundle / "preprocessing_state.json").write_text(json.dumps(representation, indent=2) + "\n")
    pca = ROOT / "artifacts/compact/plan02/h2_verified_v2_publication2/models/H2_pca.npz"
    upstream = load_bundle(ROOT / "artifacts/single/plan03a/bound/upstream.json")
    spec = json.loads(
        (
            ROOT
            / "artifacts/compact/plan02/h2_verified_v2_publication2"
            / "plan03_representation_shortlist.json"
        ).read_text()
    )["representation_specs"][0]
    train = model["pipeline"].transform(upstream["train"])
    import hashlib

    if hashlib.sha256(train.tobytes()).hexdigest() != spec["geometry"]["fit_matrix_sha256"]:
        raise ValueError("Visualization PCA train geometry mismatch")
    if checksum(pca) != spec["pca_basis"]["sha256"]:
        raise ValueError("Visualization PCA checksum mismatch")
    shutil.copyfile(pca, bundle / "visualization_pca.npz")
    shutil.copyfile(ROOT / "src/final_bundle_inference.py", bundle / "infer.py")
    shutil.copytree(
        ROOT / "src/instacart_mining",
        bundle / "instacart_mining",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    shutil.copyfile(ROOT / "src/style_experiment_io.py", bundle / "style_experiment_io.py")
    shutil.copyfile(ROOT / "requirements.lock.txt", bundle / "requirements.lock.txt")
    mapping = {"0": "Variety-oriented Shoppers", "1": "Routine-oriented Shoppers"}
    upstream['validation'].head(10).reset_index().to_parquet(
        bundle/'inference_example_validation.parquet', index=False)
    metadata = dict(
        model_id=MID,
        config=model["config"],
        features=representation["features"],
        cluster_names=mapping,
        preprocessing=representation,
        visualization_only=True,
        new_clustering_fits=0,
        preprocessing_refits=0,
        versions=dict(numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__),
        model_lock_sha256=checksum(OUT / "final_model_lock.json"),
        checksums={
            str(p.relative_to(bundle)): checksum(p)
            for p in bundle.rglob("*")
            if p.is_file() and p.name != "metadata.json"
        },
    )
    metadata["segment_descriptions"] = {
        "0": "Khách mua sắm đa dạng: basket lớn hơn, diversity cao hơn, "
        "future new-product count cao hơn và reorder share thấp hơn cluster1.",
        "1": "Khách mua sắm theo thói quen: basket nhỏ hơn, adjacent overlap cao hơn, "
        "future reorder share cao hơn; minority có history membership uncertainty.",
    }
    (OUT / "final_segment_descriptions.json").write_text(
        json.dumps(
            dict(
                names=mapping,
                descriptions=metadata["segment_descriptions"],
                interpretation="Behavioral descriptors, not natural classes or causal effects",
            ),
            indent=2,
        )
        + "\n"
    )
    (bundle / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    # Validate only using already authorized validation; bundle inference never fits.
    sample = upstream["validation"].iloc[:100]
    demo = predict_features(bundle, sample)
    np.testing.assert_array_equal(
        demo.cluster_id, model["model"].predict(model["pipeline"].transform(sample))
    )
    np.testing.assert_allclose(
        demo[["posterior_0", "posterior_1"]],
        model["model"].predict_proba(model["pipeline"].transform(sample)),
        rtol=0,
        atol=0,
    )
    # Verify raw-history engineering against official validation features on three users.
    rawdir = ROOT / "artifacts/single/plan05/h2_business_validation_v2/inputs/scoped_validation"
    orders = pd.read_parquet(rawdir / "orders.parquet")
    orders = orders.loc[orders.user_id.isin(sample.index[:3]) & orders.eval_set.eq("prior")]
    items = pd.read_parquet(
        rawdir / "prior_items.parquet", filters=[("order_id", "in", orders.order_id.tolist())]
    )
    raw_prediction = predict_history(bundle, orders, items)
    np.testing.assert_allclose(
        raw_prediction[representation["features"]],
        upstream["validation"].loc[raw_prediction.index, representation["features"]],
        rtol=1e-10,
        atol=1e-10,
    )
    sample_ids = []
    for label in (0, 1):
        ids = upstream["validation"].index[model["validation_labels"] == label]
        sample_ids.extend(
            np.random.default_rng(6100 + label).choice(ids, min(1000, len(ids)), False)
        )
    visualization = predict_features(bundle, upstream["validation"].loc[sample_ids])
    visualization["population"] = "validation"
    visualization["n_orders"] = upstream["validation"].loc[sample_ids, "n_orders"]
    visualization.rename_axis("customer_id").reset_index().to_parquet(
        OUT / "demo_visualization_validation_sample.parquet", index=False
    )
    (OUT / "bundle_qa.json").write_text(
        json.dumps(
            dict(
                status="passed",
                prediction_equivalence_users=100,
                raw_history_equivalence_users=3,
                visualization_sample_n=len(sample_ids),
                sample_population="validation",
                sample_seeds=[6100, 6101],
                pca_train_geometry_verified=True,
            ),
            indent=2,
        )
        + "\n"
    )
    print("Frozen bundle and raw-history/official prediction equivalence verified")


if __name__ == "__main__":
    with threadpool_limits(1):
        publish()
