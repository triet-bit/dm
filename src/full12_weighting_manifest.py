"""Canonical Tier1 run matrix and bounded Tier2 placeholder counts for the pilot."""

from __future__ import annotations

import json
from hashlib import sha256
from itertools import combinations, product

from instacart_mining.weighting.feature_spaces import FEATURE_GROUPS, FEATURES, group_weights

K_VALUES = tuple(range(2, 9))
SEED = 42
PILOT_REP5 = (
    "mean_gap",
    "mean_basket",
    "distinct_products",
    "reorder_rate",
    "daytime_order_share",
)


def _digest(value: object) -> str:
    """Return a stable digest for a JSON-compatible canonical value."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return sha256(encoded.encode()).hexdigest()


def _group_membership(selected: tuple[str, ...]) -> dict[str, list[str]]:
    """Map a selected feature order to the five business groups."""
    return {
        group: [name for name in names if name in selected]
        for group, names in FEATURE_GROUPS.items()
        if any(name in selected for name in names)
    }


def canonical_tier1_runs(
    scaler_hash: str,
    fit_ids_hash: str,
    screen_ids_hash: str,
    score_ids_hash: str,
    versions: dict[str, str],
    config: dict,
) -> tuple[list[dict], dict]:
    """Generate and deduplicate the complete required Tier1 matrix before any fit."""
    km_config = config["clustering"]["kmeans"]
    gmm_config = config["clustering"]["gmm"]
    kmeans_params = {
        "init": "k-means++",
        "algorithm": "lloyd",
        "n_init": km_config["n_init"],
        "max_iter": 300,
        "tol": 1e-4,
    }
    gmm_params = {
        "init_params": "kmeans",
        "n_init": gmm_config["n_init"],
        "max_iter": gmm_config["max_iter"],
        "tol": gmm_config["tol"],
        "reg_covar": gmm_config["reg_covar"],
    }
    candidates: list[dict] = []

    def append_family(
        stage: str,
        label: str,
        features: tuple[str, ...],
        alpha: float,
        policy: str,
        algorithm: str,
        k: int,
        covariance: str | None = None,
    ) -> None:
        model_params = kmeans_params if algorithm == "KMeans" else gmm_params
        weights = group_weights(features, alpha, policy)
        key = {
            "features_in_order": list(features),
            "transform": {
                "log1p": ["mean_basket", "distinct_products", "basket_iqr"],
                "signed_log1p": ["basket_size_trend"],
                "scaler": "StandardScaler",
                "scaler_fit_scope": "inner_fit",
                "scaler_hash": scaler_hash,
            },
            "group_weights": weights,
            "weight_policy": policy,
            "alpha": alpha,
            "fit_scope": "inner_fit",
            "fit_ids_sha256": fit_ids_hash,
            "prediction_scope": "inner_screen",
            "prediction_ids_sha256": screen_ids_hash,
            "metric_scope": "fixed_inner_screen_sample_5000",
            "metric_ids_sha256": score_ids_hash,
            "algorithm": algorithm,
            "model_params": model_params,
            "k": k,
            "covariance_type": covariance,
            "seed": SEED,
            "versions": versions,
        }
        feature_set_signature = {
            "features_in_order": list(features),
            "alpha": alpha,
            "weight_policy": policy,
            "weights": weights,
        }
        feature_set_id = f"fs_{_digest(feature_set_signature)[:16]}"
        candidates.append(
            {
                "stage": stage,
                "label": label,
                "features": list(features),
                "feature_set_id": feature_set_id,
                "feature_count": len(features),
                "groups_present": _group_membership(features),
                "alpha": alpha,
                "weight_policy": policy,
                "weights": weights,
                "algorithm": algorithm,
                "k": k,
                "covariance_type": covariance,
                "seed": SEED,
                "model_params": model_params,
                "canonical_key": key,
                "canonical_key_sha256": _digest(key),
            }
        )

    def add_kmeans(
        stage: str,
        label: str,
        features: tuple[str, ...],
        alpha: float = 0,
        policy: str = "rebalanced",
    ) -> None:
        for k in K_VALUES:
            append_family(stage, label, features, alpha, policy, "KMeans", k)

    # B0: the only official baseline is Full12 W0.
    add_kmeans("B0", "Full12_W0", FEATURES)

    # A3: all nonempty subsets inside each group, including 1D G3.
    group_subsets = []
    for group, members in FEATURE_GROUPS.items():
        for size in range(1, len(members) + 1):
            group_subsets.extend(
                (group, tuple(subset)) for subset in combinations(members, size)
            )
    if len(group_subsets) != 25:
        raise ValueError("The group-subset family must contain exactly25 subsets.")
    for group, subset in group_subsets:
        label = f"A3_{group}_{'+'.join(subset)}"
        add_kmeans("A3", label, subset)

    # B2: every leave-one-feature-out and every leave-one-group-out candidate.
    for dropped in FEATURES:
        selected = tuple(name for name in FEATURES if name != dropped)
        add_kmeans("B2_LOFO", f"LOFO_drop_{dropped}", selected)
    for group in FEATURE_GROUPS:
        selected = tuple(name for name in FEATURES if name not in FEATURE_GROUPS[group])
        add_kmeans("B2_LOGO", f"LOGO_drop_{group}", selected)

    # B3: exhaustive Cartesian product of one original feature from every group.
    representative_sets = [tuple(combo) for combo in product(*FEATURE_GROUPS.values())]
    if len(representative_sets) != 54 or any(len(row) != 5 for row in representative_sets):
        raise ValueError("Representative5 must contain54 five-feature combinations.")
    for index, selected in enumerate(representative_sets, start=1):
        add_kmeans("B3_Representative5", f"Representative5_{index:02d}", selected)

    # C: Full12 sensitivity across W1-W4; no post-weight rescaling.
    for alpha_id, alpha in (("W1", 0.25), ("W2", 0.5), ("W3", 0.75), ("W4", 1.0)):
        add_kmeans(f"C_{alpha_id}", f"Full12_{alpha_id}", FEATURES, alpha, "rebalanced")

    # B2 supplementary EDA controls.
    concentrations = {"hour_concentration", "weekday_concentration"}
    extra_sets = (
        (
            "Extra_drop_two_concentration",
            tuple(name for name in FEATURES if name not in concentrations),
        ),
        (
            "Extra_drop_distinct_and_concentrations",
            tuple(
                name
                for name in FEATURES
                if name != "distinct_products" and name not in concentrations
            ),
        ),
    )
    for label, selected in extra_sets:
        add_kmeans("B2_extra", label, selected)

    # B0 GMM: all four covariance families, Full12, k2..8.
    for covariance in ("spherical", "diag", "tied", "full"):
        for k in K_VALUES:
            append_family("B0_GMM", "Full12_W0", FEATURES, 0, "rebalanced", "GMM", k, covariance)

    # B2 GMM global ablations: 12 LOFO +5 LOGO (G3 is canonical duplicate) +2 controls.
    global_ablation_sets = [
        (f"LOFO_drop_{name}", tuple(col for col in FEATURES if col != name))
        for name in FEATURES
    ]
    global_ablation_sets += [
        (f"LOGO_drop_{group}", tuple(col for col in FEATURES if col not in members))
        for group, members in FEATURE_GROUPS.items()
    ]
    global_ablation_sets.extend(extra_sets)
    for label, selected in global_ablation_sets:
        append_family("B2_GMM_global", label, selected, 0, "rebalanced", "GMM", 2, "full")

    # Canonical key excludes the stage label; identical matrix/model calls share one run.
    unique: dict[str, dict] = {}
    for candidate in candidates:
        key_hash = candidate["canonical_key_sha256"]
        existing = unique.get(key_hash)
        alias = {"stage": candidate["stage"], "label": candidate["label"]}
        if existing is None:
            candidate["schedule_aliases"] = [alias]
            candidate["status"] = "pending"
            candidate["run_id"] = f"run_{key_hash[:16]}"
            unique[key_hash] = candidate
        else:
            existing["schedule_aliases"].append(alias)
    runs = sorted(
        unique.values(),
        key=lambda row: (row["stage"], row["label"], row["k"], str(row["covariance_type"])),
    )
    if len(runs) != 760:
        raise ValueError(f"Canonical Tier1 matrix must contain760 unique fits, got{len(runs)}.")
    aliases = [run for run in runs if len(run["schedule_aliases"]) > 1]
    dedup = {
        "candidate_schedule_entries_before_dedup": len(candidates),
        "canonical_unique_tier1_fits": len(runs),
        "duplicate_candidate_entries_removed": len(candidates) - len(runs),
        "canonical_runs_with_multiple_stage_aliases": len(aliases),
        "cases": [
            {
                "canonical_id": run["canonical_key_sha256"],
                "aliases": run["schedule_aliases"],
            }
            for run in aliases
        ],
        "full12_w4_vs_rebalanced_duplicate": "not applicable; only one policy is scheduled",
        "representative5_w0_vs_active_w4": "active W4 equals W0; only W0 is scheduled",
    }
    return runs, dedup


def pilot_run_ids(runs: list[dict]) -> list[str]:
    """Identify the eight K-means and two GMM canonical fits predeclared for pilot."""
    targets = [
        ("KMeans", tuple(FEATURES), 0.0, 3, None),
        ("KMeans", tuple(FEATURE_GROUPS["G2"]), 0.0, 3, None),
        ("KMeans", tuple(FEATURE_GROUPS["G4"]), 0.0, 3, None),
        ("KMeans", tuple(FEATURE_GROUPS["G5"]), 0.0, 3, None),
        ("KMeans", tuple(FEATURE_GROUPS["G3"]), 0.0, 3, None),
        (
            "KMeans",
            tuple(name for name in FEATURES if name != "distinct_products"),
            0.0,
            3,
            None,
        ),
        ("KMeans", PILOT_REP5, 0.0, 3, None),
        ("KMeans", tuple(FEATURES), 1.0, 3, None),
        ("GMM", tuple(FEATURES), 0.0, 3, "full"),
        ("GMM", tuple(FEATURES), 0.0, 3, "diag"),
    ]
    selected_ids: list[str] = []
    for algorithm, features, alpha, k, covariance in targets:
        matches = [
            run
            for run in runs
            if run["algorithm"] == algorithm
            and tuple(run["features"]) == features
            and run["alpha"] == alpha
            and run["k"] == k
            and run["covariance_type"] == covariance
        ]
        if len(matches) != 1:
            raise ValueError(f"Pilot target is not a unique Tier1 canonical fit: {targets}")
        selected_ids.append(matches[0]["canonical_key_sha256"])
    if len(set(selected_ids)) != 10:
        raise ValueError("Pilot must map to10 distinct Tier1 canonical runs.")
    return selected_ids


def tier2_budget_template() -> dict:
    """Return only locked Tier2 maximum counts; keep unset configurations pending."""
    return {
        "status": "pending_configuration",
        "adaptive_feature_sets_max": 20,
        "adaptive_weight_policies": ["W0", "W4"],
        "adaptive_k_values": list(K_VALUES),
        "adaptive_seed": SEED,
        "adaptive_screening_upper_bound": 20 * 2 * len(K_VALUES),
        "shortlist_models_max": 5,
        "shortlist_seeds": [42, 43, 44],
        "confirmation_upper_bound": 5 * 3,
        "resampling_fraction": 0.8,
        "resampling_runs_per_model": 10,
        "resampling_seed_values": list(range(42, 52)),
        "resampling_upper_bound": 5 * 10,
        "tier2_fit_upper_bound": 20 * 2 * len(K_VALUES) + 5 * 3 + 5 * 10,
        "adaptive_sets_locked": 0,
        "shortlist_models_locked": 0,
        "resampling_member_sets_locked": 0,
        "exact_canonical_tier2_run_keys": 0,
        "pending_note": "No adaptive feature sets or shortlist configurations are specified yet.",
    }
