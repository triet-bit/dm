"""Publish fit-free history tables and user-approved two-model Plan05 shortlist."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from instacart_mining.evaluation.compact_models import atomic_json
from style_experiment_io import checksum

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "artifacts/single/plan04a/run"


def publish() -> None:
    """Audit persisted partitions, render factual tables and record explicit owner approval."""
    scores = pd.read_csv(RUN / "history_stability.csv")
    transitions = pd.read_csv(RUN / "history_transitions.csv")
    predictions = pd.read_parquet(RUN / "history_predictions.parquet")
    shortlist_path = RUN / "plan05_finalist_shortlist.json"
    shortlist = json.loads(shortlist_path.read_text())
    names = {
        m["model_id"]: ("K-means" if m["config"]["algorithm"] == "kmeans" else "GMM tied")
        for m in shortlist["models"]
    }
    if set(names.values()) != {"K-means", "GMM tied"} or len(names) != 2:
        raise ValueError("Exactly two reviewed candidates required")
    if json.loads((RUN / "plan04_manifest.json").read_text())["status"] != "complete":
        raise ValueError("Plan04 incomplete")
    rows = [
        "### 31.1. History stability trên cùng cohort C20",
        "",
        "Cohort gồm 7.608 khách validation ở cả bốn views. Full history là reference, "
        "không phải ground truth. Nhãn cụm được giữ nguyên từ frozen seed42 estimator; "
        "không Hungarian-relabel giữa các prefix. Retention = overlap/n_full; "
        "Jaccard = overlap/(n_full+n_prefix−overlap).",
        "",
        "| Model | Prefix → full | ARI | NMI | Agreement (%) | Switch (%) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for mid, name in names.items():
        for w in (5, 10, 20):
            g = scores.loc[
                scores.model_id.eq(mid) & scores.window.eq(w) & scores.reference_window.eq("full")
            ].iloc[0]
            rows.append(
                f"| {name} | {w} | {g.ari:.5f} | {g.nmi:.5f} | "
                f"{100 * g.exact_agreement:.2f} | {100 * g.switch_rate:.2f} |"
            )
    rows += ["", "| Model | View | Cluster0 n (%) | Cluster1 n (%) |", "|---|---|---:|---:|"]
    for mid, name in names.items():
        f = predictions.loc[predictions.model_id.eq(mid)]
        pivot = f.pivot(index="user_id", columns="window", values="label")
        if pivot.shape != (7608, 4) or pivot.isna().any().any():
            raise ValueError("History population mismatch")
        for w in ("5", "10", "20", "full"):
            counts = pivot[w].value_counts()
            a, b = int(counts.get(0, 0)), int(counts.get(1, 0))
            rows.append(
                f"| {name} | {w} | {a} ({100 * a / 7608:.2f}) | {b} ({100 * b / 7608:.2f}) |"
            )
    rows += [
        "",
        "| Model | Prefix | Cluster(full) | Retention (%) | Jaccard |",
        "|---|---:|---:|---:|---:|",
    ]
    for mid, name in names.items():
        for w in (5, 10, 20):
            f = transitions.loc[
                transitions.model_id.eq(mid)
                & transitions.window.eq(w)
                & transitions.reference_window.eq("full")
            ]
            p = predictions.loc[predictions.model_id.eq(mid)].pivot(
                index="user_id", columns="window", values="label"
            )
            actual = pd.crosstab(p["full"], p[str(w)]).reindex(
                index=[0, 1], columns=[0, 1], fill_value=0
            )
            stored = f.pivot(index="reference_cluster", columns="cluster", values="n").reindex(
                index=[0, 1], columns=[0, 1], fill_value=0
            )
            np.testing.assert_array_equal(actual, stored)
            for c in (0, 1):
                r = f.loc[f.reference_cluster.eq(c)].iloc[0]
                overlap = int(actual.loc[c, c])
                nf = int(actual.loc[c].sum())
                nprefix = int(actual[c].sum())
                np.testing.assert_allclose(
                    [r.retention, r.jaccard], [overlap / nf, overlap / (nf + nprefix - overlap)]
                )
                rows.append(f"| {name} | {w} | {c} | {100 * r.retention:.2f} | {r.jaccard:.5f} |")
    rows += [
        "",
        "### 31.2. Transition matrices (counts)",
        "",
        "Hàng là nhãn full history (0,1); cột là nhãn prefix (0,1). "
        "Mỗi ma trận có tổng 7.608. Tỷ lệ theo hàng nằm trong `history_transitions.csv`.",
        "",
        "| Model | Prefix | Full0 → prefix0 / prefix1 | Full1 → prefix0 / prefix1 |",
        "|---|---:|---:|---:|",
    ]
    for mid, name in names.items():
        for w in (5, 10, 20):
            f = transitions.loc[
                transitions.model_id.eq(mid)
                & transitions.window.eq(w)
                & transitions.reference_window.eq("full")
            ]
            a = f.pivot(index="reference_cluster", columns="cluster", values="n")
            rows.append(
                f"| {name} | {w} | {a.loc[0, 0]} / {a.loc[0, 1]} | {a.loc[1, 0]} / {a.loc[1, 1]} |"
            )
    rows += [
        "",
        "Nguồn: `artifacts/single/plan04a/run/history_stability.csv`, "
        "`history_transitions.csv`, `history_predictions.parquet`. "
        "Không fit/predict thêm hoặc sử dụng test trong bước tổng hợp này.",
    ]
    report = ROOT / "docs/report.md"
    text = (
        report.read_text()
        .replace("## 29. Plan04B", "## 31. Plan04B")
        .replace(
            "Plan05 finalist shortlist remains `pending_review` and contains both candidates.",
            (
                "Plan05 finalist shortlist đã được chủ dự án duyệt: "
                "`complete`, `approved=true`, đúng hai candidates."
            ),
        )
    )
    if "<!-- plan04-history-review:start -->" in text:
        text = text[: text.index("<!-- plan04-history-review:start -->")]
    report.write_text(
        text
        + "\n<!-- plan04-history-review:start -->\n"
        + "\n".join(rows)
        + "\n<!-- plan04-history-review:end -->\n"
    )
    if shortlist.get("approved") is not True:
        atomic_json(RUN / "plan05_finalist_shortlist.pending_review.json", shortlist)
    shortlist.update(
        status="complete",
        approved=True,
        approved_by="project owner (explicit user review)",
        approved_at=datetime.now(ZoneInfo("Asia/Bangkok")).isoformat(),
        approval_scope=(
            "Advance exactly KM k2 and GMM tied k2 to Plan05; no final-model lock or test approval"
        ),
        evidence_hashes={
            n: checksum(RUN / n)
            for n in (
                "history_stability.csv",
                "history_transitions.csv",
                "history_predictions.parquet",
                "plan04_manifest.json",
            )
        },
    )
    atomic_json(shortlist_path, shortlist)


if __name__ == "__main__":
    publish()
