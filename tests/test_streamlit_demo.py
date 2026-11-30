"""Streamlit UI smoke, lookup and raw-history inference without model fitting."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest

from instacart_mining.demo.service import DemoService

APP = Path(__file__).resolve().parents[1] / "src/streamlit_app.py"


def test_streamlit_lookup_and_new_history():
    app = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not app.exception
    assert app.title[0].value == "Customer Atlas"
    uid = str(DemoService().map_points[0]["customer_id"])
    app.text_input(key="customer_id").input(uid)
    next(b for b in app.button if b.label == "Tra cứu").click().run()
    assert not app.exception
    assert any(m.label == "Maximum posterior" for m in app.metric)
    app.button(key="example").click().run()
    assert app.text_area(key="history_json").value
    app.button(key="infer").click().run()
    assert not app.exception
    assert len(app.session_state["new_customers"]) == 1
    assert app.session_state["selected_customer"]["source"] == "new_history"
    app.text_area(key="history_json").input("{bad")
    app.button(key="infer").click().run()
    assert not app.exception
    assert app.error
