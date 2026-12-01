"""Prefix adjusted quantities must use prefix incidences and denominators."""

import pandas as pd
import pytest

from instacart_mining.features.h2_prefix import adjusted_prefix_views


def test_prefix_recomputes_adjusted_quantities() -> None:
    orders = pd.DataFrame(
        {
            "user_id": [1] * 20,
            "order_id": range(1, 21),
            "order_number": range(1, 21),
            "days_since_prior_order": [None] + [7] * 19,
            "eval_set": ["prior"] * 20,
            "order_hour_of_day": [0] * 5 + [1] * 15,
            "order_dow": [0] * 20,
        }
    )
    items = pd.DataFrame({"order_id": range(1, 21), "product_id": range(1, 21)})
    views = adjusted_prefix_views(orders, items)
    assert views["5"].loc[1, "hour_pairwise_concentration"] == 1
    assert views["20"].loc[1, "hour_pairwise_concentration"] < 1
    assert views["5"].loc[1, "expected_distinct_3_orders"] == pytest.approx(3)
    orders.loc[0, "eval_set"] = "test"
    with pytest.raises(ValueError, match="prior-only"):
        adjusted_prefix_views(orders, items)


def test_all_nine_against_scalar_oracle() -> None:
    """Use Python sets/statistics and enumerated triples, independent of aggregators."""
    import itertools
    import statistics

    import numpy as np

    baskets = [{j % 4, j % 7 + 10} | ({99} if j % 3 == 0 else set()) for j in range(20)]
    gaps = [None] + [float(j % 6) for j in range(1, 20)]
    hours = [j % 24 for j in range(20)]
    days = [j % 7 for j in range(20)]
    orders = pd.DataFrame(
        dict(
            user_id=[1] * 20,
            order_id=range(1, 21),
            order_number=range(1, 21),
            eval_set=["prior"] * 20,
            days_since_prior_order=gaps,
            order_hour_of_day=hours,
            order_dow=days,
        )
    )
    items = pd.DataFrame(
        [(i + 1, p) for i, basket in enumerate(baskets) for p in basket],
        columns=["order_id", "product_id"],
    )
    views = adjusted_prefix_views(orders, items)
    for window, frame in views.items():
        n = 20 if window == "full" else int(window)
        sizes = [len(b) for b in baskets[:n]]
        gap = gaps[1:n]
        # NumPy quantiles implement the official linear interpolation definition.
        expected = dict(
            mean_gap=statistics.mean(gap),
            gap_iqr=np.quantile(gap, 0.75) - np.quantile(gap, 0.25),
            mean_basket=statistics.mean(sizes),
            basket_iqr=np.quantile(sizes, 0.75) - np.quantile(sizes, 0.25),
            expected_distinct_3_orders=statistics.mean(
                len(set.union(*group)) for group in itertools.combinations(baskets[:n], 3)
            ),
            basket_jaccard_mean=statistics.mean(
                len(a & b) / len(a | b) for a, b in zip(baskets[: n - 1], baskets[1:n])
            ),
            daytime_order_share=sum(9 <= h <= 16 for h in hours[:n]) / n,
        )
        for values, name in [(hours, "hour"), (days, "weekday")]:
            pairs = list(itertools.combinations(values[:n], 2))
            expected[f"{name}_pairwise_concentration"] = sum(a == b for a, b in pairs) / len(pairs)
        assert frame.loc[1].to_dict() == pytest.approx(expected)


def test_mean_gap_preserves_official_float32_precision():
    import numpy as np

    orders = pd.DataFrame(
        dict(
            user_id=[1] * 20,
            order_id=range(20),
            order_number=range(1, 21),
            eval_set=["prior"] * 20,
            days_since_prior_order=[None] + [1] * 18 + [2],
            order_hour_of_day=[10] * 20,
            order_dow=[0] * 20,
        )
    )
    items = pd.DataFrame(dict(order_id=range(20), product_id=range(20)))
    full = adjusted_prefix_views(orders, items)["full"]
    assert full.loc[1, "mean_gap"] == float(np.float32(20 / 19))
