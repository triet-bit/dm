"""Explore precomputed rules and compare basket recommendations in Streamlit."""

import json
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import pandas as pd
import streamlit as st

from instacart_mining.models.recommendation import (
    RuleRecommender,
    parse_products,
    parse_rules,
    popular_from_ranked,
    popular_ids,
)

INPUT_FILES = ("rules.csv", "products_top.csv")
RANKING_LABELS = {"confidence": "Confidence-first", "lift": "Lift-first"}
METHOD_LABELS = {**RANKING_LABELS, "popularity": "Độ phổ biến"}
ALGORITHM_LABELS = {"fpgrowth": "FP-Growth", "apriori": "Apriori"}


@dataclass(frozen=True)
class AssociationDemo:
    """Data and rankers shared by both association pages."""

    rules: pd.DataFrame
    labels: dict[int, str]
    popularity: list[int]
    recommenders: dict[str, RuleRecommender]


@st.cache_resource
def load_association(artifact_dir: Path, source_versions: tuple[int, ...]) -> AssociationDemo:
    """Load one mining run and cache both rankings for the current file versions."""
    rules = parse_rules(
        pd.read_csv(
            artifact_dir / "rules.csv",
            dtype={"antecedent_ids": "string", "consequent_id": "int64"},
            keep_default_na=False,
        )
    )
    products = parse_products(
        pd.read_csv(
            artifact_dir / "products_top.csv",
            dtype={"product_id": "int64", "product_name": "string"},
            keep_default_na=False,
        )
    )
    labels = {
        item.product_id: f"{item.product_name} ({item.product_id})"
        for item in products.itertuples(index=False)
    }
    rule_products = set(rules["consequent_id"]).union(*rules["antecedents"])
    if rule_products.difference(labels):
        raise ValueError("Có mã sản phẩm trong rules.csv bị thiếu ở products_top.csv.")

    ranks = {metric: RuleRecommender(rules, ranking=metric) for metric in RANKING_LABELS}
    return AssociationDemo(rules, labels, popular_ids(products), ranks)


def read_metadata(path: Path) -> dict:
    """Read one JSON object from a mining or evaluation export."""
    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict):
        raise ValueError(f"{path.name} phải chứa một JSON object.")
    return data


def render_basket(data: AssociationDemo, version: str) -> None:
    """Show products recommended for the basket and the rule behind each result."""
    basket_col, filter_col = st.columns([2, 1])

    ranking = filter_col.selectbox(
        "Xếp hạng theo luật",
        list(RANKING_LABELS),
        format_func=RANKING_LABELS.__getitem__,
    )
    k = filter_col.slider("Số gợi ý tối đa", min_value=1, max_value=10, value=5)

    basket_key = f"association_basket_{version}"
    if filter_col.button("Dùng giỏ mẫu", disabled=data.rules.empty):
        example = data.rules.sort_values(
            [ranking, "support"], ascending=False, kind="stable"
        ).iloc[0]["antecedents"]
        st.session_state[basket_key] = sorted(example)

    basket = basket_col.multiselect(
        "Sản phẩm đang có trong giỏ",
        data.popularity,
        format_func=data.labels.__getitem__,
        key=basket_key,
        placeholder="Tìm theo tên hoặc mã sản phẩm",
    )

    if not basket:
        return

    suggestions = data.recommenders[ranking].recommend(basket, k)
    baseline = popular_from_ranked(basket, data.popularity, k)
    left, right = st.columns([2.4, 1.2])

    with left:
        st.subheader("Gợi ý theo luật")
        if suggestions:
            rows = [
                {
                    "Món gợi ý": data.labels[row["product_id"]],
                    "Vế trái": " + ".join(
                        data.labels[item] for item in row["antecedent_ids"]
                    ),
                    "Confidence (%)": row["confidence"] * 100,
                }
                for row in suggestions
            ]
            st.dataframe(
                rows,
                hide_index=True,
                width="stretch",
                column_config={
                    "Confidence (%)": st.column_config.NumberColumn(format="%.1f"),
                },
            )
        else:
            st.info("Chưa có gợi ý theo luật cho giỏ này.")

        with st.expander("So sánh với độ phổ biến"):
            if not baseline:
                st.info("Giỏ đã có tất cả sản phẩm trong danh mục gợi ý.")
            for position, product_id in enumerate(baseline, start=1):
                st.write(f"{position}. {data.labels[product_id]}")

    if suggestions:
        with right:
            st.subheader("Luật tương ứng")
            by_product = {row["product_id"]: row for row in suggestions}
            product_ids = list(by_product)
            selected = st.selectbox(
                "Món cần giải thích",
                product_ids,
                format_func=data.labels.__getitem__,
                key=f"association_explain_{version}_{'_'.join(map(str, product_ids))}",
            )

            rule = by_product[selected]
            antecedent = " + ".join(data.labels[item] for item in rule["antecedent_ids"])
            st.write(f"{antecedent} → {data.labels[selected]}")
            st.metric("Confidence", f"{rule['confidence']:.1%}")
            st.write(f"Support {rule['support']:.3%} · Lift {rule['lift']:.2f}")


def render_rule_explorer(data: AssociationDemo, version: str) -> None:
    """Filter the exported association rules by product and rule strength."""
    product_col, order_col = st.columns([2, 1])
    product = product_col.selectbox(
        "Sản phẩm xuất hiện ở một trong hai vế",
        options=data.popularity,
        index=None,
        format_func=data.labels.__getitem__,
        placeholder="Tất cả sản phẩm",
        key=f"association_rule_product_{version}",
    )
    sort_by = order_col.selectbox(
        "Sắp xếp giảm dần",
        ["lift", "confidence", "support"],
        format_func=str.title,
    )

    left, center, right = st.columns(3)
    support = left.number_input("Support tối thiểu (%)", 0.0, 100.0, 0.0, 0.01, format="%.3f")
    confidence = center.number_input("Confidence tối thiểu (%)", 0.0, 100.0, 0.0, 1.0)
    lift = right.number_input("Lift tối thiểu", min_value=0.0, value=0.0, step=0.1)

    rules = data.rules
    mask = (
        rules["support"].mul(100).ge(support)
        & rules["confidence"].mul(100).ge(confidence)
        & rules["lift"].ge(lift)
    )
    if product is not None:
        mask &= rules["consequent_id"].eq(product) | rules["antecedents"].map(
            lambda items: product in items
        )

    filtered = rules.loc[mask].sort_values(sort_by, ascending=False, kind="stable")
    if filtered.empty:
        st.info("Không có luật phù hợp với bộ lọc hiện tại.")
        return

    st.caption(f"{len(filtered):,} / {len(rules):,} luật phù hợp")
    rows = [
        {
            "Vế trái": " + ".join(data.labels[item] for item in sorted(rule.antecedents)),
            "Vế phải": data.labels[rule.consequent_id],
            "Support (%)": rule.support * 100,
            "Confidence (%)": rule.confidence * 100,
            "Lift": rule.lift,
        }
        for rule in filtered.itertuples(index=False)
    ]
    st.dataframe(
        rows,
        hide_index=True,
        width="stretch",
        column_config={
            "Support (%)": st.column_config.NumberColumn(format="%.3f"),
            "Confidence (%)": st.column_config.NumberColumn(format="%.1f"),
            "Lift": st.column_config.NumberColumn(format="%.2f"),
        },
    )


def render_association(artifact_root: Path) -> None:
    st.title("Gợi ý mua kèm")

    artifact_dir = artifact_root / "v1"
    missing = [name for name in INPUT_FILES if not (artifact_dir / name).is_file()]
    if missing:
        st.error(f"Thiếu {', '.join(missing)} trong artifacts/association/{artifact_dir.name}.")
        return

    try:
        versions = tuple((artifact_dir / name).stat().st_mtime_ns for name in INPUT_FILES)
        data = load_association(artifact_dir, versions)
    except (OSError, ValueError) as error:
        st.error(f"Không đọc được bộ luật {artifact_dir.name}. {error}")
        return

    render_basket(data, artifact_dir.name)


def render_benchmark(path: Path) -> None:
    """Show the recorded Apriori and FP-Growth comparison."""
    if not path.is_file():
        return

    with st.expander("Benchmark Apriori và FP-Growth"):
        try:
            runs = read_metadata(path)["runs"]
            frame = pd.DataFrame.from_records(
                runs,
                columns=[
                    "algorithm",
                    "sample_orders",
                    "min_support",
                    "time_s",
                    "memory_mb",
                    "n_itemsets",
                    "status",
                ],
            )
            frame["algorithm"] = frame["algorithm"].replace(ALGORITHM_LABELS)
            frame["min_support"] = frame["min_support"].mul(100)
        except (OSError, ValueError, KeyError, TypeError):
            st.warning("Không đọc được kết quả benchmark đã lưu.")
            return

        st.dataframe(
            frame.rename(
                columns={
                    "algorithm": "Thuật toán",
                    "sample_orders": "Số giao dịch",
                    "min_support": "Min support (%)",
                    "time_s": "Thời gian (s)",
                    "memory_mb": "RAM tăng thêm (MB)",
                    "n_itemsets": "Tập phổ biến",
                    "status": "Trạng thái",
                }
            ),
            hide_index=True,
            width="stretch",
        )


def render_basket(data: AssociationDemo, version: str) -> None:
    """Build a basket and explain rule-based suggestions beside popularity."""
    setup = st.columns([2, 2, 1])
    ranking = setup[0].selectbox(
        "Xếp hạng theo luật",
        list(RANKING_LABELS),
        format_func=RANKING_LABELS.__getitem__,
    )
    k = setup[1].slider("Số gợi ý tối đa", min_value=1, max_value=10, value=5)

    basket_key = f"association_basket_{version}"
    if setup[2].button("Dùng giỏ mẫu", disabled=data.rules.empty):
        example = data.rules.sort_values(
            [ranking, "support"], ascending=False, kind="stable"
        ).iloc[0]["antecedents"]
        st.session_state[basket_key] = sorted(example)

    basket = st.multiselect(
        "Sản phẩm đang có trong giỏ",
        data.popularity,
        format_func=data.labels.__getitem__,
        key=basket_key,
        placeholder="Tìm theo tên hoặc mã sản phẩm",
    )
    if not basket:
        st.info("Chọn sản phẩm hoặc dùng giỏ mẫu để thử.")
        return

    suggestions = data.recommenders[ranking].recommend(basket, k)
    baseline = popular_from_ranked(basket, data.popularity, k)
    rules_col, baseline_col = st.columns([3, 2])

    with rules_col:
        st.subheader("Theo luật kết hợp")
        if suggestions:
            st.dataframe(
                [
                    {
                        "Sản phẩm gợi ý": data.labels[row["product_id"]],
                        "Sản phẩm kích hoạt luật": " + ".join(
                            data.labels[item] for item in row["antecedent_ids"]
                        ),
                        "Support": f"{row['support']:.3%}",
                        "Confidence": f"{row['confidence']:.1%}",
                        "Lift": f"{row['lift']:.2f}",
                    }
                    for row in suggestions
                ],
                hide_index=True,
                width="stretch",
            )
        else:
            st.info("Chưa có gợi ý theo luật cho giỏ này.")

    with baseline_col:
        st.subheader("Theo độ phổ biến")
        st.caption("Xếp theo số đơn lịch sử có sản phẩm.")
        if not baseline:
            st.info("Giỏ đã có tất cả sản phẩm trong danh mục gợi ý.")
        for position, product_id in enumerate(baseline, start=1):
            st.write(f"{position}. {data.labels[product_id]}")


def render_evaluation(artifact_dir: Path) -> None:
    """Show saved metrics only when their rule and catalog fingerprints match."""
    files = [
        artifact_dir / "recommendation" / name for name in ("validation.json", "test.json")
    ]
    if not any(path.is_file() for path in files):
        return

    with st.expander("Kết quả đánh giá offline"):
        try:
            actual = {
                name: sha256((artifact_dir / name).read_bytes()).hexdigest() for name in INPUT_FILES
            }
        except OSError:
            st.warning("Không kiểm tra được bộ luật và danh mục của lần đánh giá.")
            return

        for path in files:
            if not path.is_file():
                continue

            try:
                result = read_metadata(path)
                hashes = result.get("input_sha256", {})
                if any(hashes.get(name) != digest for name, digest in actual.items()):
                    st.warning(f"{path.name} thuộc một bộ dữ liệu khác.")
                    continue

                k = int(result["k"])
                rows = [
                    {
                        "Phương pháp": METHOD_LABELS.get(row["method"], row["method"]),
                        "Số giỏ": row["n_cases"],
                        f"Hit@{k}": f"{row['hit_rate']:.3%}",
                        f"Precision@{k}": f"{row['precision_at_k']:.3%}",
                        f"MRR@{k}": f"{row['mrr_at_k']:.4f}",
                        "Độ phủ giỏ": f"{row['basket_coverage']:.2%}",
                    }
                    for row in result["metrics"]
                ]
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                st.warning(f"Không đọc được kết quả đánh giá trong {path.name}.")
                continue

            st.markdown(f"**{path.stem.capitalize()}**")
            st.dataframe(rows, hide_index=True, width="stretch")