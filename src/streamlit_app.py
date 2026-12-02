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
    st.session_state["history_view"] = "full"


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
    st.caption("INSTACART · FROZEN GMM TIED k=2 · H2 W0 NATIVE")
    st.title("Customer Atlas")
    st.write("Khám phá hành vi mua sắm bằng bản đồ PCA 2D; nhãn cụm được predict trong H2 9 chiều.")
    a, b, c = st.columns(3)
    a.metric("Validation map", "2.000 khách")
    b.metric("Feature representation", "H2 · 9 chiều")
    c.metric("Training trong demo", "0 lần")
    st.caption(
        data["sample_note"]
        + " Hai PC giữ "
        + f"{100 * sum(data['explained_variance']):.1f}% phương sai train."
    )
    search_col, filter_col = st.columns([2, 1])
    with search_col.form("lookup"):
        customer_id = st.text_input("Tra cứu customer ID trong validation", key="customer_id")
        if st.form_submit_button("Tra cứu"):
            try:
                with threadpool_limits(1):
                    activate(app.customer(int(customer_id.strip())))
                st.rerun()
            except (ValueError, KeyError) as error:
                st.error(str(error))
    filter_name = filter_col.selectbox(
        "Hiển thị phân khúc", ["Tất cả", "Variety-oriented Shoppers", "Routine-oriented Shoppers"]
    )
    uncertainty = filter_col.checkbox("Chỉ hiện max posterior < 0,8")
    with st.expander("Thêm khách hàng mới từ raw order history"):
        st.caption(
            "3–100 prior orders; gap đầu null, các gap sau0–30; "
            "products là IDs nguyên dương duy nhất."
        )
        if st.button("Nạp ví dụ validation thật", key="example"):
            st.session_state["history_json"] = json.dumps(
                app.example(), ensure_ascii=False, indent=2
            )
        upload = st.file_uploader("Nhập file JSON", type=["json"])
        if upload is not None:
            if upload.size > 512000:
                st.error("JSON tối đa512KB.")
            else:
                content = upload.getvalue().decode("utf-8", errors="replace")
                if content != st.session_state.get("_last_upload"):
                    st.session_state["history_json"] = content
                    st.session_state["_last_upload"] = content
        text = st.text_area(
            "Lịch sử đơn hàng JSON",
            height=240,
            key="history_json",
            placeholder='{"customer_id":"Khách mới","orders":[...]}',
        )
        if st.button("Tính H2 & dự đoán", key="infer", type="primary"):
            try:
                if len(text.encode()) > 512000:
                    raise ValueError("JSON tối đa512KB.")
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
    if filter_name != "Tất cả":
        frame = frame.loc[frame.segment.eq(filter_name)]
    if uncertainty:
        frame = frame.loc[frame.max_posterior.lt(0.8)]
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
            hover_data=["customer_id", "max_posterior", "normalized_entropy", *app.features],
            labels={
                "pca_x": "PC1 · train projection",
                "pca_y": "PC2 · train projection",
                "segment": "Phân khúc",
            },
            height=630,
        )
        fig.update_traces(marker=dict(size=6, opacity=0.65))
        result = st.session_state.get("selected_customer")
        active = None
        if result:
            view = st.session_state.get("history_view", "full")
            active = next((p for p in result["trajectory"] if p["window"] == view), result["point"])
            if result["trajectory"]:
                t = pd.DataFrame(result["trajectory"])
                fig.add_trace(
                    go.Scatter(
                        x=t.pca_x,
                        y=t.pca_y,
                        mode="lines+markers+text",
                        text=t.window,
                        textposition="top center",
                        name="History trajectory",
                        marker=dict(color="#152939", size=8),
                        line=dict(color="#6C757D", dash="dash"),
                    )
                )
            fig.add_trace(
                go.Scatter(
                    x=[active["pca_x"]],
                    y=[active["pca_y"]],
                    mode="markers",
                    name="Khách đang chọn",
                    marker=dict(color="#D6A430", size=17, symbol="star"),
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
        st.caption(
            "Click/chọn điểm để mở profile; pan, zoom và hover bằng Plotly toolbar. "
            "Tọa độ gốc không đổi khi thêm khách; PCA2D không thể hiện đầy đủ9D."
        )
    with right:
        result = st.session_state.get("selected_customer")
        if not result:
            st.subheader("Customer explorer")
            st.info("Chọn điểm, tra cứu ID hoặc nhập lịch sử mới để xem profile.")
        else:
            st.subheader("Khách " + str(result["point"]["customer_id"]))
            if result["trajectory"]:
                view = st.selectbox(
                    "History view",
                    ["5", "10", "20", "full"],
                    index=3,
                    key="history_view",
                    on_change=lambda: None,
                )
                active = next(p for p in result["trajectory"] if p["window"] == view)
            else:
                active = result["point"]
                view = "full"
            label = int(active["cluster_id"])
            st.markdown("**" + data["names"][str(label)] + "**")
            count = result["point"]["n_orders"] if view == "full" else int(view)
            st.write(f"{count} prior orders · " + result["source"])
            if count < 20:
                st.warning(
                    "Lịch sử ngắn: nhãn có thể thay đổi khi có thêm đơn; "
                    "cần ít nhất20 đơn để xem trajectory C20."
                )
            st.metric("Maximum posterior", f"{100 * active['max_posterior']:.1f}%")
            st.write(f"P(0)={active['posterior_0']:.3f} · P(1)={active['posterior_1']:.3f}")
            st.write(f"Normalized entropy: {active['normalized_entropy']:.3f}")
            rows = []
            for f in app.features:
                reference = app.profiles.loc[
                    app.profiles.cluster.eq(label) & app.profiles.feature.eq(f)
                ].iloc[0]
                rows.append(
                    {
                        "Feature": f,
                        "Khách": round(active[f], 4),
                        "Segment median [Q1–Q3]": f"{reference['median']:.3f} "
                        f"[{reference['q1']:.3f}–{reference['q3']:.3f}]",
                    }
                )
            st.dataframe(pd.DataFrame(rows), hide_index=True)
            st.download_button(
                "Xuất kết quả JSON",
                json.dumps(result, ensure_ascii=False, indent=2),
                file_name="customer-segmentation.json",
                mime="application/json",
            )
    st.caption(
        "Profiles là statistics validation đã công bố. Posterior không phải "
        "classification accuracy. Full history là reference, không ground truth. "
        "Demo không đọc research test hoặc refit model/scaler/PCA."
    )


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
