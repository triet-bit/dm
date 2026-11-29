"""Compare recommendation rankings on validation and score the selected method on test."""

import argparse
import json
from functools import partial
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from instacart_mining.evaluation.recommendation import (
    CASE_DTYPES,
    decode_cases,
    encode_cases,
    evaluate_cases,
    prepare_cases,
)
from instacart_mining.models.recommendation import (
    RuleRecommender,
    parse_eval_baskets,
    parse_products,
    parse_rules,
    popular_from_ranked,
    popular_ids,
)

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("confidence", "lift", "popularity")
VALIDATION_INPUTS = ("run_config.json", "rules.csv", "products_top.csv", "eval_validation.csv")


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def _masked_cases(
    output: Path, split: str, source: Path, fingerprints: dict[str, str], products: pd.DataFrame,
    seed: int,
) -> tuple[pd.DataFrame, Path]:
    baskets_name = f"eval_{split}.csv"
    cache_inputs = fingerprints["products_top.csv"] + fingerprints[baskets_name]
    cache_key = sha256(cache_inputs.encode("ascii")).hexdigest()
    path = output / f"cases_{split}_seed_{seed}_v1_{cache_key}.csv"
    if not path.is_file():
        baskets = parse_eval_baskets(pd.read_csv(
            source / baskets_name, keep_default_na=False,
            dtype={"order_id": "int64", "user_id": "int64", "product_ids": "string",
                   "n_items": "int64"},
        ))
        cases = prepare_cases(baskets, products["product_id"], seed)
        with NamedTemporaryFile(dir=output, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
        try:
            encode_cases(cases).to_csv(temporary, index=False)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return decode_cases(pd.read_csv(
        path, dtype={**CASE_DTYPES, "basket_ids": "string"}, keep_default_na=False,
    )), path


def main() -> None:
    """Run validation or evaluate its saved selection on test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifacts", type=Path, default=Path("artifacts/association/v1"),
        help="Artifact directory. Relative paths are resolved from the project root.",
    )
    stages = parser.add_subparsers(dest="stage", required=True)
    validation = stages.add_parser("validation")
    validation.add_argument("--k", type=int, required=True)
    validation.add_argument("--metric", choices=("hit_rate",), default="hit_rate")
    stages.add_parser("test")
    args = parser.parse_args()

    source = (ROOT / args.artifacts).resolve()
    output = source / "recommendation"
    selection_path = output / "validation.json"
    inputs = VALIDATION_INPUTS + (("eval_test.csv",) if args.stage == "test" else ())
    missing = [name for name in inputs if not (source / name).is_file()]
    if missing:
        parser.error(f"Missing inputs in {source}: {', '.join(missing)}")
    fingerprints = {name: _sha256(source / name) for name in inputs}
    if args.stage == "test":
        if not selection_path.is_file():
            parser.error("Run validation before scoring test.")
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
        validation_fingerprints = {name: fingerprints[name] for name in VALIDATION_INPUTS}
        if selection.get("input_sha256") != validation_fingerprints:
            parser.error("Validation inputs changed or selection is outdated. Rerun validation.")
        k = selection["k"]
        seed = selection["seed"]
        methods = tuple(dict.fromkeys((selection["selected_method"], "popularity")))
    else:
        k = args.k
        if k <= 0:
            parser.error("--k must be positive.")
        config = json.loads((source / "run_config.json").read_text(encoding="utf-8"))
        seed = config["seed"]
        methods = METHODS

    output.mkdir(exist_ok=True)
    if args.stage == "validation":
        # Xóa kết quả chi tiết của lần validation trước (kể cả với k khác)
        for path in output.glob("validation_*_top*.csv"):
            path.unlink()
    products = parse_products(pd.read_csv(
        source / "products_top.csv", dtype={"product_id": "int64"}, keep_default_na=False,
    ))
    rules = parse_rules(pd.read_csv(
        source / "rules.csv", keep_default_na=False,
        dtype={"antecedent_ids": "string", "consequent_id": "int64"},
    ))
    cases, cases_path = _masked_cases(output, args.stage, source, fingerprints, products, seed)

    summaries = []
    for method in methods:
        if method == "popularity":
            predict = partial(popular_from_ranked, ranked_ids=popular_ids(products), k=k)
        else:
            recommender = RuleRecommender(rules, method)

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
        "input_sha256": fingerprints,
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
        (output / "test.json").unlink(missing_ok=True)
        for path in output.glob("test_*_top*.csv"):
            path.unlink()
    else:
        result["selected_method"] = selection["selected_method"]
        result["validation_sha256"] = _sha256(selection_path)
    (output / f"{args.stage}.json").write_text(
        json.dumps(result, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
