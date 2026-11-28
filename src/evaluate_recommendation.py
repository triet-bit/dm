"""Compare recommendation rankings on validation and score the selected method on test."""

import argparse
import json
from functools import partial
from pathlib import Path

from instacart_mining.evaluation.recommendation import (
    evaluate_cases,
    load_cases,
    prepare_cases,
    save_cases,
)
from instacart_mining.models.recommendation import (
    RuleRecommender,
    load_eval_baskets,
    load_products,
    load_rules,
    popular_from_ranked,
    popular_ids,
)

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("hit_rate", "hit_rate_in_catalog", "basket_coverage")
METHODS = ("confidence", "lift", "popularity")


def main() -> None:
    """Run validation or evaluate its saved selection on test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts/association/v0")
    stages = parser.add_subparsers(dest="stage", required=True)
    validation = stages.add_parser("validation")
    validation.add_argument("--k", type=int, required=True)
    validation.add_argument("--metric", choices=METRICS, required=True)
    stages.add_parser("test")
    args = parser.parse_args()

    source = args.artifacts
    output = source / "recommendation"
    selection_path = output / "validation.json"
    if args.stage == "test":
        if not selection_path.is_file():
            parser.error("Run validation before scoring test.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        k = selection["k"]
        seed = selection["seed"]
        methods = (selection["selected_method"],)
    else:
        k = args.k
        if k <= 0:
            parser.error("--k must be positive.")
        config = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
        seed = config["seed"]
        methods = METHODS

    products = load_products(source / "products_top.csv")
    baskets_path = source / f"eval_{args.stage}.csv"
    cases_path = output / f"cases_{args.stage}_seed_{seed}.csv"
    if not cases_path.is_file():
        baskets = load_eval_baskets(baskets_path)
        save_cases(prepare_cases(baskets, products["product_id"], seed), cases_path)
    cases = load_cases(cases_path)

    summaries = []
    for method in methods:
        if method == "popularity":
            predict = partial(popular_from_ranked, ranked_ids=popular_ids(products), k=k)
        else:
            recommender = RuleRecommender(load_rules(source / "rules.csv"), method)

            def predict(basket: frozenset[int]) -> list[int]:
                return [int(row["product_id"]) for row in recommender.recommend(basket, k)]

        summary, details = evaluate_cases(cases, predict, method, k)
        summaries.append(summary)
        details.to_csv(output / f"{args.stage}_{method}_top{k}.csv", index=False)

    result = {
        "split": args.stage,
        "seed": seed,
        "k": k,
        "cases_file": cases_path.name,
        "metrics": summaries,
    }
    if args.stage == "validation":
        scored = [summary for summary in summaries if summary[args.metric] is not None]
        if not scored:
            parser.error(f"No validation cases can be scored with {args.metric}.")
        winner = max(scored, key=lambda summary: float(summary[args.metric]))
        result["selection_metric"] = args.metric
        result["tie_break_order"] = METHODS
        result["selected_method"] = winner["method"]
    (output / f"{args.stage}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
