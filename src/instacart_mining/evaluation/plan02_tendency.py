"""Pure numerical cluster-tendency diagnostics for the locked Plan 02 protocol."""

from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.spatial.distance import pdist, squareform
from scipy.special import expit, logsumexp
from sklearn.neighbors import NearestNeighbors


def _matrix(x: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(x, dtype=np.float64)
    if values.ndim != 2 or min(values.shape) == 0 or not np.isfinite(values).all():
        raise ValueError('Expected a nonempty finite two-dimensional matrix')
    return values


def _identified(x: ArrayLike, ids: ArrayLike) -> tuple[NDArray, NDArray, NDArray]:
    values = _matrix(x)
    identifiers = np.asarray(ids)
    if identifiers.ndim != 1 or len(identifiers) != len(values):
        raise ValueError('IDs must be one-dimensional and match rows')
    if len(np.unique(identifiers)) != len(identifiers):
        raise ValueError('IDs must be unique')
    order = np.argsort(identifiers, kind='stable')
    return values[order], identifiers[order], order


def hopkins(X: ArrayLike, ids: ArrayLike, seed: int, m: int = 250) -> dict[str, Any]:
    """Compute dimension-exponent Hopkins using full-reference, ID-excluded neighbors.

    Constant dimensions are excluded only from this diagnostic. All-constant or
    all-zero distance denominators return undefined; duplicate points retain their
    zero neighbor distance. ``m`` must not exceed the number of reference rows.
    """
    values, identifiers, _ = _identified(X, ids)
    if not 1 <= m <= len(values) or len(values) < 2:
        raise ValueError('Require at least two rows and 1 <= m <= number of rows')
    nonconstant = np.ptp(values, axis=0) > 0
    values = values[:, nonconstant]
    dimension = values.shape[1]
    rng = np.random.default_rng(seed)
    sample = rng.choice(len(values), size=m, replace=False)
    result: dict[str, Any] = {
        'seed': int(seed), 'm': m, 'n_reference': len(values),
        'dimension': dimension, 'exponent': dimension,
        'sampled_ids': identifiers[sample].tolist(),
        'duplicate_fraction': float(1 - len(np.unique(values, axis=0)) / len(values)),
        'nearest_tie_fraction': None, 'zero_real_distance_fraction': None,
        'hopkins': None, 'status': 'undefined', 'reason': 'all_constant_columns',
    }
    if dimension == 0:
        return result
    # Three neighbors detect ties while excluding exactly the sampled row ID.
    neighbors = NearestNeighbors(n_neighbors=min(3, len(values)), n_jobs=1).fit(values)
    distances, indices = neighbors.kneighbors(values[sample])
    w = np.empty(m)
    ties = np.zeros(m, dtype=bool)
    for row, reference_index in enumerate(sample):
        other = distances[row, indices[row] != reference_index]
        w[row] = other[0]
        ties[row] = len(other) > 1 and other[0] == other[1]
    synthetic = rng.uniform(values.min(axis=0), values.max(axis=0), size=(m, dimension))
    u = neighbors.kneighbors(synthetic, n_neighbors=1, return_distance=True)[0][:, 0]
    result['nearest_tie_fraction'] = float(ties.mean())
    result['zero_real_distance_fraction'] = float((w == 0).mean())
    log_u = logsumexp(dimension * np.log(u[u > 0])) if np.any(u > 0) else -np.inf
    log_w = logsumexp(dimension * np.log(w[w > 0])) if np.any(w > 0) else -np.inf
    if np.isneginf(log_u) and np.isneginf(log_w):
        result['reason'] = 'zero_distance_denominator'
        return result
    result.update(hopkins=float(expit(log_u - log_w)), status='ok', reason=None)
    return result


def vat_ivat(X: ArrayLike, ids: ArrayLike) -> tuple[NDArray, NDArray, NDArray]:
    """Return original-row Prim order, Euclidean VAT, and MST minimax iVAT.

    Sorting IDs resolves all ties. The start is the smallest-ID endpoint among
    globally farthest pairs. Pair distances and minimax construction use O(n²)
    storage and work; no all-pairs shortest-path algorithm is used.
    """
    values, _, original = _identified(X, ids)
    distances = squareform(pdist(values, metric='euclidean'))
    n = len(values)
    start = int(np.where(distances == distances.max())[0][0])
    selected = np.zeros(n, dtype=bool)
    selected[start] = True
    order = [start]
    nearest = distances[start].copy()
    parent = np.full(n, start, dtype=int)
    minimax = np.zeros_like(distances)
    for _ in range(1, n):
        candidate = int(np.argmin(np.where(selected, np.inf, nearest)))
        old = np.asarray(order)
        # Parent is already selected; its minimax row is therefore complete.
        path = np.maximum(nearest[candidate], minimax[parent[candidate], old])
        minimax[candidate, old] = path
        minimax[old, candidate] = path
        selected[candidate] = True
        order.append(candidate)
        improve = distances[candidate] < nearest
        equal_lower_parent = (distances[candidate] == nearest) & (candidate < parent)
        update = (~selected) & (improve | equal_lower_parent)
        nearest[update] = distances[candidate, update]
        parent[update] = candidate
    permutation = np.asarray(order)
    index = np.ix_(permutation, permutation)
    return original[permutation], distances[index], minimax[index]


def null_draws(
    X: ArrayLike, n_fit: int, n_eval: int, kind: str, seed: int,
) -> tuple[NDArray, NDArray, dict[str, Any]]:
    """Draw independent null fit/eval samples in the existing native feature space.

    Uniform uses a full-dimensional PCA-rotated box. Gaussian uses the unbiased
    empirical covariance, clips negative eigenvalues to zero, and reports the
    numerical rank with an explicit eigenvalue tolerance. Streams are separated
    by null kind and fit/eval role using SeedSequence.
    """
    values = _matrix(X)
    aliases = {'U': 'uniform', 'G': 'gaussian'}
    kind = aliases.get(kind, kind.lower())
    if kind not in {'uniform', 'gaussian'}:
        raise ValueError('kind must be uniform/U or gaussian/G')
    if len(values) < 2 or n_fit < 1 or n_eval < 1:
        raise ValueError('Require two reference rows and positive sample sizes')
    center = values.mean(axis=0)
    centered = values - center
    covariance = centered.T @ centered / (len(values) - 1)
    eigenvalues, rotation = np.linalg.eigh(covariance)
    negative_count = int((eigenvalues < 0).sum())
    eigenvalues = np.maximum(eigenvalues, 0)
    tolerance = float(np.max(eigenvalues) * max(values.shape) * np.finfo(float).eps)
    rank = int((eigenvalues > tolerance).sum())
    # Tolerance describes rank; Gaussian preserves every positive eigenvalue.
    streams = np.random.SeedSequence([int(seed), int(kind == 'gaussian')]).spawn(2)
    rngs = [np.random.default_rng(stream) for stream in streams]
    meta: dict[str, Any] = {
        'kind': kind, 'seed': int(seed), 'rank': rank,
        'rank_tolerance': tolerance, 'negative_eigenvalues_clipped': negative_count,
        'n_reference': len(values), 'n_fit': n_fit, 'n_eval': n_eval,
        'dimension': values.shape[1], 'covariance_ddof': 1,
        'stream_spawn_keys': [list(stream.spawn_key) for stream in streams],
    }
    if kind == 'uniform':
        projected = centered @ rotation
        lower, upper = projected.min(axis=0), projected.max(axis=0)
        # Roundoff in null eigenspaces must not add synthetic dimensions.
        lower[eigenvalues <= tolerance] = 0
        upper[eigenvalues <= tolerance] = 0
        draws = [rng.uniform(lower, upper, size=(n, values.shape[1])) @ rotation.T + center
                 for rng, n in zip(rngs, (n_fit, n_eval), strict=True)]
        meta.update(box_min=lower.tolist(), box_max=upper.tolist())
    else:
        factor = rotation * np.sqrt(eigenvalues)
        draws = [rng.standard_normal((n, values.shape[1])) @ factor.T + center
                 for rng, n in zip(rngs, (n_fit, n_eval), strict=True)]
    return draws[0], draws[1], meta


def _valid_positive(row: dict[str, Any]) -> bool:
    value = row.get('inertia')
    return (row.get('status', 'ok') in {'ok', 'complete'} and value is not None
            and np.isfinite(value) and value > 0)


def gap_statistics(
    real_rows: Sequence[dict[str, Any]], uniform_rows: Sequence[dict[str, Any]],
    B: int | None = None,
) -> list[dict[str, Any]]:
    """Reuse uniform inertia for Gap and its smallest-k one-standard-error rule.

    Each k needs the same replicate IDs, at least two replicates, and strictly
    positive finite inertia. Missing/failed replicates invalidate selection.
    Pass expected B to detect replicas absent from every k; otherwise B is inferred.
    """
    real = {int(row['k']): row for row in real_rows}
    if len(real) != len(real_rows):
        raise ValueError('Real rows must contain one row per k')
    replicate_ids = {row['replicate'] for row in uniform_rows}
    expected_b = len(replicate_ids) if B is None else B
    if B is not None and B < 1:
        raise ValueError('B must be positive')
    if len(replicate_ids) > expected_b:
        raise ValueError('More replicate IDs than expected B')
    output = []
    for k, row in sorted(real.items()):
        matched = [r for r in uniform_rows if int(r['k']) == k]
        valid = (expected_b >= 2 and len(replicate_ids) == expected_b
                 and len(matched) == expected_b
                 and {r['replicate'] for r in matched} == replicate_ids
                 and _valid_positive(row) and all(_valid_positive(r) for r in matched))
        result = {'k': k, 'gap': None, 's_k': None, 'B': expected_b, 'n_observed': len(matched),
                  'status': 'undefined', 'reason': 'invalid_inertia_or_replicates'}
        if valid:
            logs = np.log([r['inertia'] for r in matched])
            result.update(gap=float(logs.mean() - np.log(row['inertia'])),
                          s_k=float(logs.std(ddof=1) * np.sqrt(1 + 1 / len(logs))),
                          status='ok', reason=None)
        output.append(result)
    selected = None
    selection_status = 'undefined'
    if output and all(row['status'] == 'ok' for row in output):
        ks = [row['k'] for row in output]
        if ks == list(range(1, max(ks) + 1)):
            selected, selection_status = max(ks), 'boundary'
            for left, right in zip(output[:-1], output[1:], strict=True):
                if left['gap'] >= right['gap'] - right['s_k']:
                    selected, selection_status = left['k'], 'one_se'
                    break
    for row in output:
        row.update(selected_k=selected, selection_status=selection_status)
    return output


def _score(row: dict[str, Any]) -> float | None:
    value = row.get('silhouette', row.get('native_silhouette'))
    if (int(row['k']) < 2 or row.get('status', 'ok') not in {'ok', 'complete'}
            or value is None or not np.isfinite(value)):
        return None
    return float(value)


def summarize_null(
    real_rows: Sequence[dict[str, Any]], null_rows: Sequence[dict[str, Any]], B: int = 20,
) -> dict[str, Any]:
    """Compare held-out maxima over k; withhold Monte Carlo tail if B is incomplete.

    A replicate is invalid if every k is undefined. Failed rows remain visible in
    ``replicates`` counts. The plus-one tail is exploratory for fitted nulls.
    """
    if B < 1:
        raise ValueError('B must be positive')
    real_scores = [(s, int(row['k'])) for row in real_rows if (s := _score(row)) is not None]
    real_max, real_k = max(real_scores, key=lambda item: (item[0], -item[1])) \
        if real_scores else (None, None)
    groups: dict[Any, list[dict[str, Any]]] = {}
    for row in null_rows:
        groups.setdefault(row['replicate'], []).append(row)
    if len(groups) > B:
        raise ValueError('More replicate IDs than expected B')
    replicates = []
    for replicate, rows in sorted(groups.items()):
        scores = [(s, int(row['k'])) for row in rows if (s := _score(row)) is not None]
        maximum, selected = max(scores, key=lambda item: (item[0], -item[1])) \
            if scores else (None, None)
        replicates.append({'replicate': replicate, 'max_silhouette': maximum,
                           'selected_k': selected, 'status': 'ok' if scores else 'invalid',
                           'n_undefined': sum(int(r['k']) >= 2 for r in rows) - len(scores)})
    maxima = np.array([r['max_silhouette'] for r in replicates
                       if r['max_silhouette'] is not None])
    complete = len(maxima) == B and real_max is not None
    result = {'B': B, 'n_observed': len(groups), 'n_valid': len(maxima),
              'n_invalid': B - len(maxima), 'real_max': real_max, 'real_selected_k': real_k,
              'status': 'ok' if complete else 'incomplete', 'replicates': replicates,
              'null_median': None, 'null_q1': None, 'null_q3': None,
              'null_min': None, 'null_max': None, 'effect_real_minus_null_median': None,
              'tail_fraction': None, 'monte_carlo_tail': None, 'tail_resolution': 1 / (B + 1)}
    if len(maxima):
        median = float(np.median(maxima))
        result.update(null_median=median, null_q1=float(np.quantile(maxima, .25)),
                      null_q3=float(np.quantile(maxima, .75)), null_min=float(maxima.min()),
                      null_max=float(maxima.max()))
        if real_max is not None:
            count = int((maxima >= real_max).sum())
            result.update(effect_real_minus_null_median=real_max - median,
                          tail_fraction=count / len(maxima))
            if complete:
                result['monte_carlo_tail'] = (1 + count) / (B + 1)
    return result
