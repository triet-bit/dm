"""Pure prior/final joins and descriptive fixed-model future validation."""
from __future__ import annotations

import hashlib
import json
from itertools import combinations

import numpy as np
import pandas as pd

PRIMARY_OUTCOMES = (
    'next_basket_size', 'next_reorder_rate', 'next_new_product_count', 'next_gap',
)
HISTORY_COHORTS = ('3–5', '6–10', '11–20', '21–50', '51–99', 'outside')


def history_cohorts(history: pd.Series) -> pd.Series:
    """Assign declared inclusive history ranges and preserve out-of-range users."""
    result = pd.Series('outside', index=history.index, dtype=object)
    for lower, upper, name in ((3, 5, '3–5'), (6, 10, '6–10'), (11, 20, '11–20'),
                               (21, 50, '21–50'), (51, 99, '51–99')):
        result.loc[history.between(lower, upper)] = name
    return result


def _require(frame: pd.DataFrame, columns: list[str], name: str) -> None:
    if not set(columns).issubset(frame.columns):
        raise ValueError(f'{name}: missing columns {set(columns) - set(frame.columns)}')
    if frame[columns].isna().any().any():
        raise ValueError(f'{name}: missing required values')


def build_future_outcomes(users: list[int], orders: pd.DataFrame, prior_items: pd.DataFrame,
                          final_items: pd.DataFrame, products: pd.DataFrame
                          ) -> tuple[pd.DataFrame, dict]:
    """Join only caller-authorized users; reject leakage and ambiguous basket definitions.

    Orders must already be restricted to the authorized split. Item tables may contain other
    orders; their rows are filtered before any basket values or product joins are inspected.
    Missing observed final baskets are excluded with an explicit eligibility audit. Reordered
    inconsistency is a hard gate requiring an upstream data decision, never an implicit fix.
    """
    ids = pd.Index(users, name='user_id')
    if ids.has_duplicates or ids.hasnans:
        raise ValueError('Authorized user IDs must be unique and present')
    _require(orders, ['user_id', 'order_id', 'eval_set', 'order_number'], 'orders')
    if not orders.user_id.isin(ids).all() or set(orders.user_id) != set(ids):
        raise ValueError('Orders must cover exactly authorized users')
    if orders.order_id.duplicated().any() or orders.duplicated(['user_id', 'order_number']).any():
        raise ValueError('Duplicate order ID or user order number')
    if not orders.eval_set.isin(['prior', 'train', 'test']).all():
        raise ValueError('Unknown eval_set')
    prior_orders = orders.loc[orders.eval_set.eq('prior'), ['user_id', 'order_id', 'order_number']]
    finals = orders.loc[~orders.eval_set.eq('prior')].copy()
    if finals.user_id.duplicated().any() or set(finals.user_id) != set(ids):
        raise ValueError('Require exactly one final order per authorized user')
    latest = prior_orders.groupby('user_id').order_number.max()
    if set(latest.index) != set(ids) or not (
        finals.set_index('user_id').order_number > latest.reindex(finals.user_id)
    ).all():
        raise ValueError('Final order must follow prior history for every user')
    for column in ('days_since_prior_order', 'order_dow', 'order_hour_of_day'):
        if column not in finals:
            raise ValueError(f'Missing final metadata {column}')
    for column, lower, upper in (('days_since_prior_order', 0, 30), ('order_dow', 0, 6),
                                 ('order_hour_of_day', 0, 23)):
        values = finals[column]
        if values.isna().any() or not values.between(lower, upper).all():
            raise ValueError(f'Invalid final metadata {column}')
    for frame, name in ((prior_items, 'prior_items'), (final_items, 'final_items')):
        if not {'order_id', 'product_id'}.issubset(frame):
            raise ValueError(f'{name}: missing order_id/product_id')
    prior = prior_items.loc[prior_items.order_id.isin(prior_orders.order_id)].copy()
    final = final_items.loc[final_items.order_id.isin(finals.order_id)].copy()
    _require(prior, ['order_id', 'product_id'], 'prior_items')
    _require(final, ['order_id', 'product_id', 'reordered'], 'final_items')
    if prior.duplicated(['order_id', 'product_id']).any() or final.duplicated(
        ['order_id', 'product_id']
    ).any():
        raise ValueError('Duplicate product within basket; basket definition is distinct lines')
    if not set(prior.order_id).issuperset(prior_orders.order_id):
        raise ValueError('Missing prior basket; union prior products is incomplete')
    if not final.reordered.isin([0, 1]).all():
        raise ValueError('Reordered flags must be binary')
    if final.order_id.isin(finals.loc[finals.eval_set.eq('test'), 'order_id']).any():
        raise ValueError('Instacart eval_set=test must have no released final basket')
    _require(products, ['product_id', 'aisle_id', 'department_id'], 'products')
    if products.product_id.duplicated().any():
        raise ValueError('Duplicate product metadata')
    if not set(pd.concat([prior.product_id, final.product_id])).issubset(products.product_id):
        raise ValueError('Incomplete product metadata join')
    prior = prior.merge(prior_orders[['user_id', 'order_id']], on='order_id',
                        validate='many_to_one')
    final = final.merge(finals[['user_id', 'order_id']], on='order_id', validate='many_to_one')
    prior_pairs = pd.MultiIndex.from_frame(prior[['user_id', 'product_id']].drop_duplicates())
    seen = pd.MultiIndex.from_frame(final[['user_id', 'product_id']]).isin(prior_pairs)
    if not np.array_equal(seen.astype(int), final.reordered.to_numpy()):
        raise ValueError('Reordered flags disagree with union prior products; decision required')
    final = final.merge(products, on='product_id', validate='many_to_one')
    final['is_new'] = ~seen
    grouped = final.groupby('user_id')
    result = grouped.agg(next_basket_size=('product_id', 'size'),
                         next_reorder_rate=('reordered', 'mean'),
                         next_new_product_count=('is_new', 'sum'))
    metadata = finals.set_index('user_id')
    for source, destination in [('days_since_prior_order', 'next_gap'), ('order_dow', 'next_day'),
                                ('order_hour_of_day', 'next_hour')]:
        result[destination] = metadata[source].reindex(result.index)
    for category in ('department', 'aisle'):
        counts = pd.crosstab(final.user_id, final[f'{category}_id'])
        shares = counts.div(counts.sum(axis=1), axis=0)
        shares.columns = [f'next_{category}_share_{x}' for x in shares.columns]
        result = result.join(shares)
    result = result.reindex(ids[ids.isin(result.index)])
    cohort_ids = sorted(int(x) for x in result.index)
    return result, {
        'authorized_n': len(ids), 'eligible_count': len(result),
        'eligible_ids': cohort_ids,
        'cohort_hash': hashlib.sha256(json.dumps(cohort_ids).encode()).hexdigest(),
        'unobserved_final_count': int(finals.eval_set.eq('test').sum()),
        'missing_basket_count': int((finals.eval_set.eq('train') &
                                     ~finals.order_id.isin(final.order_id)).sum()),
        'basket_definition': 'distinct product item lines; duplicates rejected',
        'reordered_mismatch_count': 0,
        'gap_definition': 'recorded days_since_prior_order, right capped at 30; zero valid',
        'category_denominator': 'final basket item lines per user',
    }


def _stats(values: np.ndarray) -> dict:
    valid = values[np.isfinite(values)]
    return dict(n=len(valid), mean=float(valid.mean()) if len(valid) else np.nan,
                median=float(np.median(valid)) if len(valid) else np.nan,
                q1=float(np.quantile(valid, .25)) if len(valid) else np.nan,
                q3=float(np.quantile(valid, .75)) if len(valid) else np.nan,
                p10=float(np.quantile(valid, .1)) if len(valid) else np.nan,
                p90=float(np.quantile(valid, .9)) if len(valid) else np.nan)


def _eta(values: np.ndarray, labels: np.ndarray) -> float:
    total = ((values - values.mean()) ** 2).sum()
    if not total:
        return np.nan
    return float(sum(np.sum(labels == c) * (values[labels == c].mean() - values.mean()) ** 2
                     for c in np.unique(labels)) / total)


def _overlap(left: np.ndarray, right: np.ndarray) -> float:
    bins = np.histogram_bin_edges(np.concatenate([left, right]), bins=20)
    a, _ = np.histogram(left, bins=bins)
    b, _ = np.histogram(right, bins=bins)
    return float(np.minimum(a / len(left), b / len(right)).sum())


def summarize_future(outcomes: pd.DataFrame, labels: pd.Series, history: pd.Series,
                     bootstrap: int = 500, seed: int = 5100) -> dict:
    """Describe common observed cohort with paired-user percentile uncertainty.

    Each bootstrap draws the same users jointly for all outcomes and cluster labels.
    CIs for cluster minus whole-cohort means use these paired draws. Empty-cluster
    replicates are undefined and reported; no resampling or imputation hides them.
    """
    if labels.index.has_duplicates or labels.isna().any() or history.index.has_duplicates:
        raise ValueError('Unique user labels/history required')
    if outcomes.index.has_duplicates or not outcomes.index.isin(labels.index).all():
        raise ValueError('Outcome users must be uniquely aligned to labeled split')
    if not labels.index.isin(history.index).all() or history.reindex(labels.index).isna().any():
        raise ValueError('History must cover all labeled users')
    if not set(PRIMARY_OUTCOMES).issubset(outcomes) or bootstrap < 1:
        raise ValueError('Primary outcomes and positive bootstrap count required')
    if not np.isfinite(outcomes.to_numpy(float)).all():
        raise ValueError('Outcome cohort contains nonfinite values; eligibility decision required')
    cluster_values = np.sort(labels.unique())
    observed = labels.reindex(outcomes.index).to_numpy()
    cohorts = history_cohorts(history)
    eligibility = []
    for cluster in cluster_values:
        full_ids = labels.index[labels.eq(cluster)]
        eligible_ids = full_ids[full_ids.isin(outcomes.index)]
        missing_ids = full_ids[~full_ids.isin(outcomes.index)]
        eligibility.append(dict(cluster=cluster, total_n=len(full_ids),
                                eligible_n=len(eligible_ids),
                                eligibility_rate=len(eligible_ids) / len(full_ids),
                                history_mean_all=float(history.loc[full_ids].mean()),
                                history_mean_observed=float(history.loc[eligible_ids].mean()),
                                history_mean_missing=float(history.loc[missing_ids].mean())))
    values = outcomes.to_numpy(float)
    rng = np.random.default_rng(seed)
    differences = {(c, j): [] for c in cluster_values for j in range(4)}
    cohort_values = cohorts.reindex(outcomes.index).to_numpy()
    cohort_differences = {
        (c, cohort, j): [] for c in cluster_values for cohort in HISTORY_COHORTS
        for j in range(4)
    }
    pair_differences = {
        (a, b, cohort, j): [] for a, b in combinations(cluster_values, 2)
        for cohort in ('all', *HISTORY_COHORTS) for j in range(4)
    }
    # Cache only B*n_primary*k summaries, never the B*n_users resample matrix.
    primary_indices = [outcomes.columns.get_loc(name) for name in PRIMARY_OUTCOMES]
    if len(values):
        for _ in range(bootstrap):
            draw = rng.integers(0, len(values), len(values))
            sample, sampled_labels = values[:, primary_indices][draw], observed[draw]
            sampled_cohorts = cohort_values[draw]
            for cluster in cluster_values:
                keep = sampled_labels == cluster
                if keep.any():
                    for j in range(len(primary_indices)):
                        differences[cluster, j].append(sample[keep, j].mean() -
                                                       sample[:, j].mean())
                for cohort in HISTORY_COHORTS:
                    cell = keep & (sampled_cohorts == cohort)
                    if cell.any():
                        for j in range(len(primary_indices)):
                            cohort_differences[cluster, cohort, j].append(
                                sample[cell, j].mean())
            for left, right in combinations(cluster_values, 2):
                left_mask = sampled_labels == left
                right_mask = sampled_labels == right
                if left_mask.any() and right_mask.any():
                    for j in range(len(primary_indices)):
                        pair_differences[left, right, 'all', j].append(
                            sample[left_mask, j].mean() - sample[right_mask, j].mean())
                for cohort in HISTORY_COHORTS:
                    left_mask = (sampled_labels == left) & (sampled_cohorts == cohort)
                    right_mask = (sampled_labels == right) & (sampled_cohorts == cohort)
                    if left_mask.any() and right_mask.any():
                        for j in range(len(primary_indices)):
                            pair_differences[left, right, cohort, j].append(
                                sample[left_mask, j].mean() - sample[right_mask, j].mean())
    by_cluster, metrics, conditional, pairs = [], [], [], []
    for column, name in enumerate(outcomes):
        all_values = values[:, column]
        metrics.append(dict(outcome=name, statistic='eta_squared',
                            value=_eta(all_values, observed) if len(values) else np.nan,
                            n=len(values)))
        metrics.append(dict(outcome=name, statistic='cohort_mean',
                            value=float(all_values.mean()) if len(values) else np.nan,
                            n=len(values)))
        cohort_row = dict(cluster='all', outcome=name, **_stats(all_values))
        is_category = name.startswith(('next_department_share_', 'next_aisle_share_'))
        basket_sizes = outcomes.next_basket_size.to_numpy(float)
        if is_category:
            cohort_row.update(pooled_share=float(np.average(all_values, weights=basket_sizes))
                              if len(values) else np.nan,
                              pooled_item_lines=float(basket_sizes.sum()),
                              pooled_denominator='final basket item lines')
        by_cluster.append(cohort_row)
        for cluster in cluster_values:
            x = all_values[observed == cluster]
            row = dict(cluster=cluster, outcome=name, **_stats(x),
                       difference_vs_cohort=float(x.mean() - all_values.mean())
                       if len(x) else np.nan)
            if is_category:
                sizes = basket_sizes[observed == cluster]
                row.update(pooled_share=float(np.average(x, weights=sizes)) if len(x) else np.nan,
                           pooled_item_lines=float(sizes.sum()),
                           pooled_denominator='final basket item lines')
            if name in PRIMARY_OUTCOMES:
                draws = differences[cluster, PRIMARY_OUTCOMES.index(name)]
                row.update(ci_low=float(np.quantile(draws, .025)) if draws else np.nan,
                           ci_high=float(np.quantile(draws, .975)) if draws else np.nan,
                           bootstrap_valid=len(draws), bootstrap_requested=bootstrap)
            by_cluster.append(row)
            for cohort in HISTORY_COHORTS:
                keep = (observed == cluster) & cohorts.reindex(outcomes.index).eq(cohort).to_numpy()
                conditional.append(dict(cluster=cluster, outcome=name, history_cohort=cohort,
                                        **_stats(all_values[keep])))
                if name in PRIMARY_OUTCOMES:
                    draws = cohort_differences[
                        cluster, cohort, PRIMARY_OUTCOMES.index(name)]
                    conditional[-1].update(
                        ci_low=float(np.quantile(draws, .025)) if draws else np.nan,
                        ci_high=float(np.quantile(draws, .975)) if draws else np.nan,
                        bootstrap_valid=len(draws), bootstrap_requested=bootstrap)
        if name in PRIMARY_OUTCOMES:
            j = PRIMARY_OUTCOMES.index(name)
            for left, right in combinations(cluster_values, 2):
                x, y = all_values[observed == left], all_values[observed == right]
                variance = ((x.var(ddof=1) + y.var(ddof=1)) / 2
                            if len(x) > 1 and len(y) > 1 else np.nan)
                overall_draws = pair_differences[left, right, 'all', j]
                pairs.append(dict(outcome=name, cluster_a=left, cluster_b=right,
                                  history_cohort='all',
                                  n_a=len(x), n_b=len(y),
                                  mean_difference=float(x.mean() - y.mean())
                                  if len(x) and len(y) else np.nan,
                                  standardized_mean_difference=float((x.mean()-y.mean()) /
                                                                     np.sqrt(variance))
                                  if variance > 0 else np.nan,
                                  histogram_overlap_20_bins=_overlap(x, y)
                                  if len(x) and len(y) else np.nan,
                                  ci_low=float(np.quantile(overall_draws, .025))
                                  if overall_draws else np.nan,
                                  ci_high=float(np.quantile(overall_draws, .975))
                                  if overall_draws else np.nan,
                                  bootstrap_valid=len(overall_draws),
                                  bootstrap_requested=bootstrap))
                for cohort in HISTORY_COHORTS:
                    cohort_mask = cohort_values == cohort
                    left_cell = (observed == left) & cohort_mask
                    right_cell = (observed == right) & cohort_mask
                    a, b = all_values[left_cell], all_values[right_cell]
                    draws = pair_differences[left, right, cohort, j]
                    pairs.append(dict(
                        outcome=name, cluster_a=left, cluster_b=right,
                        history_cohort=cohort, n_a=len(a), n_b=len(b),
                        mean_difference=float(a.mean() - b.mean()) if len(a) and len(b)
                        else np.nan,
                        standardized_mean_difference=np.nan,
                        histogram_overlap_20_bins=_overlap(a, b) if len(a) and len(b)
                        else np.nan,
                        ci_low=float(np.quantile(draws, .025)) if draws else np.nan,
                        ci_high=float(np.quantile(draws, .975)) if draws else np.nan,
                        bootstrap_valid=len(draws), bootstrap_requested=bootstrap))
    return dict(by_cluster=pd.DataFrame(by_cluster), metrics=pd.DataFrame(metrics),
                conditional=pd.DataFrame(conditional), eligibility=pd.DataFrame(eligibility),
                pairwise=pd.DataFrame(pairs), bootstrap_protocol=dict(
                    B=bootstrap, seed=seed, unit='paired observed user',
                    statistic='cluster mean minus whole observed cohort mean',
                    interval='percentile 2.5/97.5', model='fixed; selection uncertainty excluded'))
