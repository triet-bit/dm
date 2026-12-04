"""Streamlit customer atlas using only frozen inference and validation demo assets."""

from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from threadpoolctl import threadpool_limits

from instacart_mining.demo.association import render_association
from instacart_mining.demo.service import DemoService

ROOT = Path(__file__).resolve().parents[1]
ASSOCIATION_DIR = ROOT / "artifacts" / "association"
BENCHMARK_PATH = ROOT / "docs" / "rules_benchmark.json"

@st.cache_resource
def service() -> DemoService:
    """Verify the bundle once; no model/scaler/PCA fitting."""
    with threadpool_limits(1):
        return DemoService()


def activate(result: dict) -> None:
    """Select a customer without mutating the base visualization sample."""
    st.session_state["selected_customer"] = result


def main() -> None:
    """Render the selected demo tab."""
    st.set_page_config(
        page_title="Instacart Shopping Mining",
        page_icon="🛒",
        layout="wide",
    )

    st.markdown(
        '<h1 style="text-align: center;">Instacart — Báo cáo hành vi mua sắm</h1>',
        unsafe_allow_html=True,
    )

    customer_tab, association_tab = st.tabs(
        ["Phân khúc khách hàng", "Gợi ý mua kèm"],
        key="demo_tabs",
        on_change="rerun",
    )

    if customer_tab.open:
        with customer_tab:
            try:
                render_customer_atlas()
            except FileNotFoundError:
                st.error("Thiếu gói Customer Atlas. Giải nén artifacts phân cụm theo README.")

    if association_tab.open:
        with association_tab:
            render_association(ASSOCIATION_DIR)
            
def render_customer_atlas() -> None:
    app = service()
    data = app.map_data()
    st.title("Customer Atlas")
    st.write(
        "Mỗi điểm là một khách validation; màu là phân khúc do GMM dự đoán "
        "trên 9 feature H2, chiếu xuống 2 chiều PCA để hiển thị."
    )
    with st.form("lookup"):
        customer_id = st.text_input("Tra cứu customer ID trong validation", key="customer_id")
        if st.form_submit_button("Tra cứu"):
            try:
                with threadpool_limits(1):
                    activate(app.customer(int(customer_id.strip())))
                st.rerun()
            except (ValueError, KeyError) as error:
                st.error(str(error))
    with st.expander("Thêm khách hàng mới từ lịch sử đơn hàng"):
        a, b = st.columns(2)
        if a.button("Nạp ví dụ validation thật", key="example"):
            st.session_state["history_json"] = json.dumps(
                app.example(), ensure_ascii=False, indent=2
            )
        infer = b.button("Tính H2 & dự đoán", key="infer", type="primary")
        st.caption(
            "Tùy chọn: sửa JSON hoặc nhập file. 3–100 prior orders; gap đầu null, "
            "các gap sau 0–30; products là IDs nguyên dương duy nhất."
        )
        upload = st.file_uploader("Nhập file JSON", type=["json"])
        if upload is not None:
            if upload.size > 512000:
                st.error("JSON tối đa 512KB.")
            else:
                content = upload.getvalue().decode("utf-8", errors="replace")
                if content != st.session_state.get("_last_upload"):
                    st.session_state["history_json"] = content
                    st.session_state["_last_upload"] = content
        text = st.text_area(
            "Lịch sử đơn hàng JSON",
            height=160,
            key="history_json",
            placeholder='{"customer_id":"Khách mới","orders":[...]}',
        )
        if infer:
            try:
                if len(text.encode()) > 512000:
                    raise ValueError("JSON tối đa 512KB.")
                payload = json.loads(text)
                if not isinstance(payload, dict):
                    raise ValueError("Cần JSON object.")
                with threadpool_limits(1):
                    result = app.infer(payload)
                extras = st.session_state.setdefault("new_customers", [])
                result["lookup_key"] = str(len(extras))
                extras.append(result)
                activate(result)
                st.rerun()
            except (ValueError, KeyError, TypeError) as error:
                st.error(str(error))
    points = []
    for point in data["points"]:
        points.append(dict(point, lookup_key=str(point["customer_id"]), origin="validation"))
    for index, result in enumerate(st.session_state.get("new_customers", [])):
        points.append(dict(result["point"], lookup_key=str(index), origin="new_history"))
    frame = pd.DataFrame(points)
    frame["segment"] = frame.cluster_id.map({int(k): v for k, v in data["names"].items()})
    result = st.session_state.get("selected_customer")
    left, right = st.columns([2.4, 1.2])
    with left:
        fig = px.scatter(
            frame,
            x="pca_x",
            y="pca_y",
            color="segment",
            color_discrete_map={
                "Variety-oriented Shoppers": "#3C78B5",
                "Routine-oriented Shoppers": "#E07A5F",
            },
            custom_data=["lookup_key", "origin"],
            hover_data=["customer_id", "max_posterior", *app.features],
            labels={"pca_x": "PC1", "pca_y": "PC2", "segment": "Phân khúc"},
            height=630,
        )
        fig.update_traces(marker=dict(size=6, opacity=0.65))
        if result:
            point = result["point"]
            fig.add_trace(
                go.Scatter(
                    x=[point["pca_x"]],
                    y=[point["pca_y"]],
                    mode="markers",
                    name="Khách đang chọn",
                    marker=dict(
                        color="#D6A430",
                        size=22,
                        symbol="star",
                        line=dict(color="#152939", width=1.5),
                    ),
                    hovertemplate="Khách đang chọn<extra></extra>",
                )
            )
        fig.update_layout(
            uirevision="frozen-h2-map",
            clickmode="event+select",
            legend=dict(orientation="h", y=1.1),
            margin=dict(l=10, r=10, t=45, b=10),
            plot_bgcolor="white",
        )
        selection = st.plotly_chart(
            fig,
            key="atlas",
            on_select="rerun",
            selection_mode="points",
            config={"scrollZoom": True, "displaylogo": False},
        )
        clicked = selection.selection.points
        signature = json.dumps(clicked, sort_keys=True)
        if signature != st.session_state.get("_last_selection"):
            st.session_state["_last_selection"] = signature
            if clicked and clicked[-1].get("customdata"):
                key, origin = clicked[-1]["customdata"][:2]
                if origin == "validation":
                    activate(app.customer(int(key)))
                else:
                    activate(st.session_state["new_customers"][int(key)])
                st.rerun()
        st.caption("Click một điểm hoặc tra cứu ID để xem hồ sơ khách.")
    with right:
        if not result:
            st.subheader("Hồ sơ khách")
            st.info("Chọn điểm, tra cứu ID hoặc thêm khách mới để xem hồ sơ.")
        else:
            point = result["point"]
            label = int(point["cluster_id"])
            prefix = "Khách " if result["source"] == "validation" else ""
            st.subheader(prefix + str(point["customer_id"]))
            st.markdown("**" + data["names"][str(label)] + "**")
            st.write(f"{point['n_orders']} prior orders")
            st.metric("Maximum posterior", f"{100 * point['max_posterior']:.1f}%")
            rows = []
            for f in app.features:
                reference = app.profiles.loc[
                    app.profiles.cluster.eq(label) & app.profiles.feature.eq(f)
                ].iloc[0]
                rows.append(
                    {
                        "Feature": f,
                        "Khách": round(point[f], 4),
                        "Median nhóm [Q1–Q3]": f"{reference['median']:.3f} "
                        f"[{reference['q1']:.3f}–{reference['q3']:.3f}]",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True)
    with st.expander("Ghi chú phương pháp"):
        st.markdown(
            f"- {data['sample_note']}\n"
            f"- Hai PC giữ {100 * sum(data['explained_variance']):.1f}% phương sai train; "
            "nhãn được predict trong 9 chiều, PCA 2D chỉ để hiển thị.\n"
            "- Model GMM tied k=2 đã đóng băng; demo không fit/refit model, scaler hay PCA "
            "và không đọc research test.\n"
            "- Profile là median [Q1–Q3] của validation. Posterior là mixture "
            "responsibility, không phải classification accuracy.\n"
            "- Khách mới chỉ lưu trong session, không ghi vào data/ hoặc artifacts."
        )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
