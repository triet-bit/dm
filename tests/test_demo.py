"""Read-only real-bundle demo regressions, including REST and raw-history inference."""

import json

import pytest
from threadpoolctl import threadpool_limits

from instacart_mining.demo.service import DemoService


@pytest.fixture(scope="module")
def service():
    with threadpool_limits(1):
        yield DemoService()


def test_live_history_equivalence_and_map_immutability(service):
    before = json.dumps(service.map_data(), sort_keys=True)
    example = service.example()
    result = service.infer(example)
    uid = int(example["customer_id"].split()[-1])
    existing = service.customer(uid)
    assert result["point"]["cluster_id"] == existing["point"]["cluster_id"]
    for feature in service.features + ["posterior_0", "posterior_1", "pca_x", "pca_y"]:
        assert result["point"][feature] == pytest.approx(existing["point"][feature], abs=1e-8)
    assert [p["window"] for p in result["trajectory"]] == ["5", "10", "20", "full"]
    assert json.dumps(service.map_data(), sort_keys=True) == before


@pytest.mark.parametrize("case", ["short", "duplicates", "gap", "hour", "future", "number"])
def test_raw_history_validation(service, case):
    example = json.loads(json.dumps(service.example()))
    if case == "short":
        example["orders"] = example["orders"][:2]
    if case == "duplicates":
        example["orders"][0]["products"] = [1, 1]
    if case == "gap":
        example["orders"][1]["days_since_prior_order"] = None
    if case == "hour":
        example["orders"][0]["order_hour_of_day"] = 24
    if case == "future":
        example["orders"][0]["eval_set"] = "train"
    if case == "number":
        example["orders"][0]["order_number"] = 2
    with pytest.raises(ValueError):
        service.infer(example)


def test_short_valid_history_and_unknown_customer(service):
    example = json.loads(json.dumps(service.example()))
    example["orders"] = example["orders"][:3]
    result = service.infer(example)
    assert result["point"]["short_history_warning"] is True
    assert result["trajectory"] == []
    assert sum(result["point"][f"posterior_{c}"] for c in (0, 1)) == pytest.approx(1)
    with pytest.raises(ValueError, match="validation"):
        service.customer(-1)


