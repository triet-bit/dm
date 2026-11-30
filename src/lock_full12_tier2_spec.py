"""Lock adaptive screening and five-slot shortlist rules without executing Tier2."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd

from full12_tier1_engine import digest, read_json
from full12_weighting_io import checksum
from instacart_mining.weighting.feature_spaces import FEATURE_GROUPS, group_weights
from instacart_mining.weighting.tier2_rules import (
    EPSILON,
    OBJECTIVES,
    adaptive_candidates,
    choose_representative,
)
from style_experiment_io import code_checksum, save_json

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "artifacts/full12_feature_weighting/selection"


def main() -> None:
    """Build exact adaptive canonical keys and explicit conditional confirmation roles."""
    measurement = read_json(OUTPUT / "measurement_manifest.json")
    if any((ROOT / "artifacts/full12_feature_weighting/tier2").glob("**/checkpoint.json")):
        raise ValueError("Do not revise the selection protocol after Tier2 fitting starts.")
    if measurement["status"] != "complete" or measurement["new_clustering_fits"] != 0:
        raise ValueError("Completed measurement-only evidence is required.")
    for name, expected in measurement["outputs"].items():
        if checksum(OUTPUT / name) != expected:
            raise ValueError(f"Selection measurement output changed: {name}")
    measured_code = code_checksum(
        [
            ROOT / "src/analyze_full12_tier1_selection.py",
            ROOT / "src/instacart_mining/weighting/selection.py",
        ]
    )
    if measured_code != measurement["code_hash"]:
        raise ValueError("Measurement implementation differs from the completed evidence.")
    tier1 = ROOT / "artifacts/full12_feature_weighting/tier1"
    manifest = read_json(tier1 / "experiment_manifest.json")
    if manifest["signature"] != measurement["source_signature"]:
        raise ValueError("Selection measurements belong to a different Tier1 protocol.")
    metrics = pd.read_csv(tier1 / "metrics.csv", float_precision="round_trip")
    anchor = read_json(OUTPUT / "anchor.json")["k"]
    baseline_grid = metrics.loc[metrics.algorithm.eq("KMeans") & metrics.label.eq("Full12_W0")]
    expected_anchor = baseline_grid.sort_values(
        ["scoring_R0.silhouette_mean", "scoring_R1.silhouette_mean", "k"],
        ascending=[False, False, True],
        kind="stable",
    ).iloc[0]
    if anchor != int(expected_anchor.k):
        raise ValueError("Anchor record differs from its declared Tier1 rule.")
    representative = choose_representative(metrics, anchor)
    runs = manifest["runs"]
    tier1_by_hash = {row["canonical_key_sha256"]: row for row in runs}
    km_baselines = {
        spec["k"]: spec
        for spec in runs
        if spec["algorithm"] == "KMeans" and spec["label"] == "Full12_W0"
    }
    candidates = adaptive_candidates()
    adaptive_runs = {}
    for candidate in candidates:
        selected = candidate["features"]
        for alpha in (0, 1.0):
            weights = group_weights(selected, alpha, "rebalanced")
            representation = {
                "features_in_order": selected,
                "alpha": alpha,
                "weight_policy": "rebalanced",
                "weights": weights,
            }
            for k in range(2, 9):
                spec = deepcopy(km_baselines[k])
                key = spec["canonical_key"]
                key.update(
                    {
                        "features_in_order": selected,
                        "alpha": alpha,
                        "weight_policy": "rebalanced",
                        "group_weights": weights,
                    }
                )
                key_hash = digest(key)
                if key_hash in adaptive_runs:
                    adaptive_runs[key_hash]["candidate_aliases"].append(candidate["id"])
                    continue
                old = tier1_by_hash.get(key_hash)
                spec.update(
                    {
                        "stage": "Tier2_adaptive",
                        "label": candidate["id"],
                        "features": selected,
                        "feature_count": len(selected),
                        "weights": weights,
                        "alpha": alpha,
                        "feature_set_id": f"fs_{digest(representation)[:16]}",
                        "groups_present": {
                            g: [f for f in names if f in selected]
                            for g, names in FEATURE_GROUPS.items()
                            if any(f in selected for f in names)
                        },
                        "canonical_key_sha256": key_hash,
                        "run_id": f"run_{key_hash[:16]}",
                        "candidate_aliases": [candidate["id"]],
                        "schedule_aliases": [{"stage": "Tier2_adaptive", "label": candidate["id"]}],
                        "status": "reusable_tier1" if old else "not_run",
                        "source_tier1_run_id": old["run_id"] if old else None,
                        "role": "paired_M3a_W0" if alpha == 0 else "paired_M3b_active_W4",
                    }
                )
                adaptive_runs[key_hash] = spec
    new_count = sum(spec["status"] == "not_run" for spec in adaptive_runs.values())
    controls = {
        "S1": km_baselines[anchor],
        "S2": next(
            spec
            for spec in runs
            if spec["algorithm"] == "KMeans"
            and spec["label"] == "Full12_W4"
            and spec["k"] == anchor
        ),
        "S3": next(spec for spec in runs if spec["run_id"] == representative.run_id),
    }
    fixed = {
        role: {
            key: spec[key]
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
        for role, spec in controls.items()
    }
    gmm = next(
        spec
        for spec in runs
        if spec["algorithm"] == "GMM"
        and spec["k"] == anchor
        and spec["label"] == "Full12_W0"
        and spec["covariance_type"] == "full"
    )
    adaptive_manifest = {
        "status": "locked_not_executed",
        "source_signature": manifest["signature"],
        "candidate_count": len(candidates),
        "candidate_cap": 20,
        "candidates": candidates,
        "nominal_fit_entries": len(candidates) * 2 * 7,
        "unique_adaptive_configurations": len(adaptive_runs),
        "reusable_tier1_configurations": len(adaptive_runs) - new_count,
        "new_adaptive_fits_required": new_count,
        "source_manifest_sha256": checksum(tier1 / "experiment_manifest.json"),
        "runs": list(adaptive_runs.values()),
    }
    save_json(OUTPUT / "adaptive_manifest.json", adaptive_manifest)
    rules = {
        "status": "locked_before_tier2",
        "anchor_k": anchor,
        "anchor_rule": read_json(OUTPUT / "anchor.json"),
        "scope": "exploratory rules derived after Tier1; no final feature selection",
        "eligibility": (
            "converged complete, finite reference metrics, no empty clusters; "
            "no business size cutoff"
        ),
        "pareto_by": ["algorithm", "k"],
        "pareto_objectives": OBJECTIVES,
        "epsilon": EPSILON,
        "epsilon_meaning": "numeric equality only; not an equivalence margin",
        "representative_role_rule": (
            "Representative5 Pareto at anchor k; max R1, max R0, min history, "
            "max min-cluster share, run_id"
        ),
        "main_adaptive_gate": (
            "R0>=M0, R1>=M0, history<=M0, with strict improvement in one of these or feature count"
        ),
        "adaptive_dominator_ties": (
            "min feature_count; max min-cluster share; max R0; max R1; "
            "min history; W0 before W4; run_id"
        ),
        "no_dominator_rule": (
            "keep Full12 W0 as primary input; adaptive Pareto max R0/R1 "
            "then min history/dimension is diagnostic only"
        ),
        "confirmation_slots_max": 5,
        "fixed_roles": fixed,
        "role_names": {
            "S1": "M0 Full12 W0 KMeans",
            "S2": "M1 Full12 W4 KMeans",
            "S3": "M2 Representative5 KMeans",
            "S4": "M3 adaptive KMeans",
            "S5": "GMM matched to primary KMeans features, weights and k",
        },
        "conditional_roles": {
            "S4": "choose_adaptive returns adaptive_run_id; diagnostic if no baseline dominator",
            "S5": {
                "algorithm": "GMM",
                "covariance_type": "full",
                "k": anchor,
                "model_params": gmm["model_params"],
                "features_weights": "S4 if observed baseline dominator, otherwise S1",
                "covariance_source_run_id": gmm["run_id"],
            },
        },
        "confirmation_seeds": [42, 43, 44],
        "confirmation_scope": "official train -> validation",
        "resampling": {
            "fraction": 0.8,
            "rounding": "floor",
            "repeats": 10,
            "sampling_seeds": list(range(42, 52)),
            "model_seed": 42,
            "IDs": "default_rng(seed).permutation(sorted official train IDs)[:floor(.8*n)]",
            "shared_memberships_across_models": True,
            "scaler_fit_scope": "each resample only",
        },
        "validation_scoring_sample": (
            "reuse existing ordered 5000-ID validation sample; verify hash"
        ),
        "adaptive_screening_scope": "frozen inner-fit/inner-screen and 5000 scoring IDs",
        "not_allowed": [
            "use test",
            "choose new inputs on validation",
            "add GMM screening grid",
            "retune confirmation k on validation",
            "post-hoc tolerance margin",
            "adaptive W1-W3",
            "Tier3",
        ],
        "confirmation_fit_upper_bound": 15,
        "resampling_fit_upper_bound": 50,
        "tier2_nominal_fit_upper_bound": len(candidates) * 14 + 65,
        "new_fit_upper_bound_before_confirmation_reuse": new_count + 65,
        "exact_confirmation_keys_locked": False,
        "reason": (
            "S4 and S5 depend on adaptive outcomes; bind by these frozen rules, "
            "then canonicalize/dedup before fitting"
        ),
        "rules_code_sha256": checksum(ROOT / "src/instacart_mining/weighting/tier2_rules.py"),
        "adaptive_manifest_sha256": checksum(OUTPUT / "adaptive_manifest.json"),
        "anchor_record_sha256": checksum(OUTPUT / "anchor.json"),
        "tier2_started": False,
        "test_evaluated": False,
    }
    save_json(OUTPUT / "tier2_selection_rules.json", rules)
    print(
        {
            "adaptive_sets": len(candidates),
            "adaptive_unique": len(adaptive_runs),
            "reused": len(adaptive_runs) - new_count,
            "new_adaptive_fits": new_count,
            "anchor_k": anchor,
            "representative": representative.label,
            "new_tier2_fit_upper_bound": new_count + 65,
        }
    )


if __name__ == "__main__":
    main()
