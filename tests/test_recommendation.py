import json
import sys

import pandas as pd
import pytest

from evaluate_recommendation import main
from instacart_mining.evaluation.recommendation import (
    CASE_DTYPES,
    decode_cases,
    encode_cases,
    evaluate_cases,
    prepare_cases,
)
from instacart_mining.models.recommendation import (
    parse_rules,
    recommend,
    recommend_popular,
)


@pytest.fixture
def rules():
    return pd.DataFrame(
        [
            {
                "antecedent_ids": "12",
                "antecedents": frozenset({12}),
                "consequent_id": 90,
                "consequent_name": "Product 90",
                "support": 0.02,
                "confidence": 0.6,
                "lift": 2.0,
            },
            {
                "antecedent_ids": "12|45",
                "antecedents": frozenset({12, 45}),
                "consequent_id": 90,
                "consequent_name": "Product 90",
                "support": 0.01,
                "confidence": 0.8,
                "lift": 3.0,
            },
            {
                "antecedent_ids": "12",
                "antecedents": frozenset({12}),
                "consequent_id": 100,
                "consequent_name": "Product 100",
                "support": 0.015,
                "confidence": 0.4,
                "lift": 5.0,
            },
        ]
    )


def test_requires_all_antecedents(rules):
    pair_rule = rules[rules["antecedent_ids"].eq("12|45")]

    assert recommend([12], pair_rule) == []
    assert recommend([12, 45], pair_rule)[0]["product_id"] == 90


def test_excludes_existing_products(rules):
    results = recommend([12, 45, 90], rules)

    assert [row["product_id"] for row in results] == [100]


def test_keeps_best_rule_for_duplicate_product(rules):
    results = recommend([12, 45], rules)

    assert [row["product_id"] for row in results] == [90, 100]
    assert results[0]["confidence"] == 0.8
    assert results[0]["antecedent_ids"] == [12, 45]


def test_ranking_and_k(rules):
    results = recommend([12, 45], rules, k=1, ranking="lift")

    assert [row["product_id"] for row in results] == [100]


def test_empty_and_unmatched_baskets(rules):
    assert recommend([], rules) == []
    assert recommend([999], rules) == []


def test_tie_break_is_independent_of_input_order(rules):
    tied = rules[rules["antecedent_ids"].eq("12")].copy()
    tied[["support", "confidence", "lift"]] = [0.01, 0.5, 2.0]

    forward = recommend([12], tied)
    reversed_rows = recommend([12], tied.iloc[::-1])

    assert forward == reversed_rows
    assert [row["product_id"] for row in forward] == [90, 100]


def test_popularity_baseline():
    products = pd.DataFrame(
        {
            "product_id": [100, 12, 90],
            "n_orders": [20, 100, 20],
        }
    )

    assert recommend_popular([12], products, k=2) == [90, 100]


def test_invalid_options(rules):
    with pytest.raises(ValueError):
        recommend([12], rules, k=0)

    with pytest.raises(ValueError):
        recommend([12], rules, ranking="unknown")


def test_load_rules_parses_complete_antecedents(tmp_path, rules):
    path = tmp_path / "rules.csv"
    rules.drop(columns="antecedents").to_csv(path, index=False)

    loaded = parse_rules(pd.read_csv(path, dtype={"antecedent_ids": "string"}))

    assert loaded.loc[1, "antecedents"] == frozenset({12, 45})
    assert recommend([12, 45], loaded, k=1)[0]["product_id"] == 90


def test_masked_cases_round_trip(tmp_path):
    original_items = {2: frozenset({1, 2, 3}), 1: frozenset({1, 4}), 3: frozenset({2})}
    baskets = pd.DataFrame(
        {
            "order_id": [2, 1, 3],
            "user_id": [20, 10, 30],
            "items": list(original_items.values()),
        }
    )
    cases = prepare_cases(baskets, [1, 2], seed=42)
    pd.testing.assert_frame_equal(
        cases, prepare_cases(baskets.iloc[::-1], [1, 2], seed=42)
    )
    path = tmp_path / "cases.csv"
    encode_cases(cases).to_csv(path, index=False)
    restored = decode_cases(pd.read_csv(path, dtype={**CASE_DTYPES, "basket_ids": "string"}))
    pd.testing.assert_frame_equal(restored, cases)
    assert restored["order_id"].tolist() == [1, 2]
    for order_id, basket, target_id in restored[
        ["order_id", "basket", "target_id"]
    ].itertuples(index=False, name=None):
        assert isinstance(order_id, int)
        assert isinstance(basket, frozenset)
        assert isinstance(target_id, int)
        assert basket | {target_id} == original_items[order_id]
        assert target_id not in basket

    summary, _ = evaluate_cases(restored, lambda _: [], "empty", k=1)
    assert summary["n_cases"] == 2
    assert summary["hit_rate"] == 0


def test_duplicate_items_cannot_create_an_empty_masked_basket(tmp_path):
    baskets = pd.DataFrame({"order_id": [1], "user_id": [2], "items": [[10, 10]]})
    cases = prepare_cases(baskets, [10])
    assert cases.empty

    path = tmp_path / "empty_cases.csv"
    encode_cases(cases).to_csv(path, index=False)
    restored = decode_cases(pd.read_csv(path, dtype={**CASE_DTYPES, "basket_ids": "string"}))
    pd.testing.assert_frame_equal(restored, cases)
    summary, details = evaluate_cases(restored, lambda _: [], "empty", k=1)
    assert details.empty
    assert summary["n_cases"] == 0
    assert summary["hit_rate"] is None


def test_cli_scores_selection_and_baseline_on_test(tmp_path, rules, monkeypatch):
    rules.drop(columns="antecedents").to_csv(tmp_path / "rules.csv", index=False)
    (tmp_path / "products_top.csv").write_text(
        "product_id,product_name,n_orders\n12,A,2\n45,B,1\n90,C,1\n",
        encoding="utf-8",
    )
    (tmp_path / "run_config.json").write_text('{"seed": 42}', encoding="utf-8")
    for split, order_id in (("validation", 1), ("test", 2)):
        (tmp_path / f"eval_{split}.csv").write_text(
            f"order_id,user_id,product_ids,n_items\n{order_id},{order_id},12|45|90,3\n",
            encoding="utf-8",
        )
    argv = ["evaluate_recommendation", "--artifacts", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", [*argv, "test"])
    with pytest.raises(SystemExit, match="2"):
        main()

    monkeypatch.setattr(sys, "argv", [*argv, "validation", "--k", "2", "--metric", "hit_rate"])
    main()
    output = tmp_path / "recommendation"
    validation = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    assert len(validation["metrics"]) == 3
    assert not (output / "test.json").exists()

    monkeypatch.setattr(sys, "argv", [*argv, "test"])
    main()
    test = json.loads((output / "test.json").read_text(encoding="utf-8"))
    assert test["k"] == validation["k"]
    assert [summary["method"] for summary in test["metrics"]] == [
        *dict.fromkeys((validation["selected_method"], "popularity"))
    ]


    rules_path = tmp_path / "rules.csv"
    rules_path.write_bytes(rules_path.read_bytes() + b"\n")
    with pytest.raises(SystemExit, match="2"):
        main()

    monkeypatch.setattr(sys, "argv", [*argv, "validation", "--k", "2"])
    old_cache = validation["cases_file"]
    catalog_path = tmp_path / "products_top.csv"
    catalog_path.write_bytes(catalog_path.read_bytes() + b"100,D,1\n")
    main()
    updated = json.loads((output / "validation.json").read_text(encoding="utf-8"))
    assert updated["cases_file"] != old_cache
    assert not (output / "test.json").exists()
    assert not list(output.glob("test_*_top*.csv"))


def test_evaluate_cases_records_hits_and_ranks():
    cases = pd.DataFrame(
        {
            "order_id": [1, 2, 3],
            "basket": [frozenset({1}), frozenset({2}), frozenset({3})],
            "target_id": [50, 50, 50],
            "target_in_catalog": [True, True, True],
        }
    )
    guesses = {1: [50], 2: [40, 50], 3: [40]}
    summary, details = evaluate_cases(cases, lambda basket: guesses[min(basket)], "example", k=2)
    assert details["hit"].tolist() == [True, True, False]
    assert details["target_rank"].iloc[:2].tolist() == [1, 2]
    assert pd.isna(details["target_rank"].iloc[2])
    assert summary["hit_rate"] == pytest.approx(2 / 3)
    assert summary["precision_at_k"] == pytest.approx(1 / 3)
    assert summary["mrr_at_k"] == pytest.approx(0.5)
