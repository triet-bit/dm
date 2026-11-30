"""Fit-free raw-unit customer profiles with explicit user and cohort denominators."""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd

HISTORY_BINS = ('3–5', '6–10', '11–20', '21–50', '51–99', 'outside')


def history_cohorts(history: pd.Series) -> pd.Series:
    """Assign the prescribed history intervals, retaining all outside/missing users."""
    result = pd.Series('outside', index=history.index, dtype='object')
    for lower, upper, name in zip((3, 6, 11, 21, 51), (5, 10, 20, 50, 99), HISTORY_BINS):
        result.loc[history.between(lower, upper)] = name
    return result


def _stats(values: pd.Series, bounds: tuple[float, float]) -> dict:
    valid = values.dropna()
    return {
        'n': len(values), 'n_valid': len(valid), 'n_missing': int(values.isna().sum()),
        'mean': valid.mean(), 'median': valid.median(),
        'q1': valid.quantile(.25), 'q3': valid.quantile(.75),
        'p10': valid.quantile(.1), 'p90': valid.quantile(.9),
        'lower_boundary_rate': valid.eq(bounds[0]).mean() if len(valid) else np.nan,
        'upper_boundary_rate': valid.eq(bounds[1]).mean() if len(valid) else np.nan,
        'boundary_definition': 'empirical_validation_min/max',
        'lower_boundary': bounds[0], 'upper_boundary': bounds[1],
    }


def _eta(values: pd.Series, labels: pd.Series) -> float:
    valid = values.dropna()
    if valid.empty:
        return np.nan
    grand = valid.mean()
    total = float(((valid - grand) ** 2).sum())
    grouped = valid.groupby(labels.reindex(valid.index))
    between = sum(len(group) * (group.mean() - grand) ** 2 for _, group in grouped)
    return float(between / total) if total else np.nan


def profile_customers(
    raw: pd.DataFrame,
    labels: pd.Series,
    scalar_columns: Sequence[str],
    history_column: str,
    timing_columns: Sequence[str] = (),
    category_columns: Sequence[str] = (),
    input_features: Sequence[str] = (),
) -> dict:
    """Describe aligned customers without fitting, imputing, or naming segments.

    Share columns must already be per-user prior-only shares. Pooled category shares
    require prior item-line denominators and must be supplied separately by the caller.
    Missing raw values remain missing. Boundary rates use empirical full-cohort extrema,
    rather than assuming unknown features have natural bounds of zero and one.
    """
    if raw.empty or raw.index.has_duplicates or raw.index.hasnans:
        raise ValueError('Raw profiles require nonempty unique user IDs')
    if labels.index.has_duplicates or labels.index.hasnans or labels.isna().any():
        raise ValueError('Labels require unique user IDs and complete assignments')
    if len(raw) != len(labels) or set(raw.index) != set(labels.index):
        raise ValueError('Labels must cover exactly the profile user IDs')
    labels = labels.reindex(raw.index)
    groups = {'scalar': list(scalar_columns), 'timing': list(timing_columns),
              'category': list(category_columns)}
    columns = [column for items in groups.values() for column in items]
    if not columns or len(columns) != len(set(columns)):
        raise ValueError('Profile columns must be nonempty and disjoint')
    for column in set(columns + [history_column]):
        if column not in raw:
            raise ValueError(f'Missing raw profile column: {column}')
        values = raw[column].to_numpy(dtype=float)
        if np.isinf(values).any():
            raise ValueError(f'Infinite raw profile value: {column}')
    for column in list(timing_columns) + list(category_columns):
        values = raw[column].dropna()
        if not values.between(0, 1).all():
            raise ValueError(f'Invalid per-user share: {column}')
    clusters = sorted(labels.unique(), key=str)
    bins = history_cohorts(raw[history_column])
    boundaries = {column: (raw[column].min(), raw[column].max()) for column in columns}
    sizes = pd.DataFrame([
        {'cluster': cluster, 'n': int(labels.eq(cluster).sum()),
         'share': labels.eq(cluster).mean(),
         'small_cluster': bool(labels.eq(cluster).mean() < .01)} for cluster in clusters
    ])
    profiles, conditional, effects, standardized = [], [], [], []
    for group, group_columns in groups.items():
        for column in group_columns:
            role = 'input' if column in input_features else 'outside_input'
            for cluster in clusters:
                selected = labels.eq(cluster)
                profiles.append({
                    'cluster': cluster, 'feature': column, 'group': group,
                    'feature_role': role, 'statistic_weighting': 'per_user',
                    **_stats(raw.loc[selected, column], boundaries[column]),
                })
            if group != 'scalar':
                continue
            effects.append({'feature': column, 'feature_role': role,
                            'eta_squared': _eta(raw[column], labels),
                            'n_valid': int(raw[column].notna().sum()),
                            'scale': 'raw', 'independent_validation': False})
            for cohort in HISTORY_BINS:
                in_cohort = bins.eq(cohort)
                eta = _eta(raw.loc[in_cohort, column], labels.loc[in_cohort])
                for cluster in clusters:
                    selected = in_cohort & labels.eq(cluster)
                    conditional.append({
                        'cluster': cluster, 'history_bin': cohort, 'feature': column,
                        'feature_role': role, 'eta_squared': eta,
                        **_stats(raw.loc[selected, column], boundaries[column]),
                    })
            support = [cohort for cohort in HISTORY_BINS if all(
                raw.loc[bins.eq(cohort) & labels.eq(cluster), column].notna().any()
                for cluster in clusters
            )]
            support_mask = bins.isin(support)
            weights = bins[support_mask].value_counts(normalize=True)
            for cluster in clusters:
                adjusted = sum(
                    weights[cohort] * raw.loc[
                        bins.eq(cohort) & labels.eq(cluster), column].mean()
                    for cohort in support
                ) if support else np.nan
                standardized.append({
                    'cluster': cluster, 'feature': column, 'standardized_mean': adjusted,
                    'common_support_bins': '|'.join(support),
                    'common_support_user_share': support_mask.mean(),
                    'weighting': 'full_cohort_user_proportion_on_common_support',
                })
    profile_frame = pd.DataFrame(profiles)
    cards = []
    for row in sizes.itertuples(index=False):
        cards.append(f'## Cluster {row.cluster}\n\nn={row.n}; share={row.share:.6f}; '
                     f'below_1_percent={row.small_cluster}.\n')
        cluster_profiles = profile_frame.loc[profile_frame.cluster.eq(row.cluster)]
        for value in cluster_profiles.itertuples(index=False):
            cards.append(f'- {value.feature}: median={value.median:.6g}; '
                         f'Q1/Q3={value.q1:.6g}/{value.q3:.6g}; '
                         f'valid/missing={value.n_valid}/{value.n_missing}; '
                         f'role={value.feature_role}.')
        cards.append('\nCluster name and business action hypothesis require validation review.\n')
    return {'profiles': profile_frame, 'sizes': sizes,
            'conditional': pd.DataFrame(conditional), 'effects': pd.DataFrame(effects),
            'standardized': pd.DataFrame(standardized), 'cards': '\n'.join(cards)}
