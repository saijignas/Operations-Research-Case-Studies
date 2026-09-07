from slotting.classification import classify_abc, compute_demand_frequency
from slotting.models import Order


def test_compute_demand_frequency_counts_order_lines():
    orders = [
        Order(id="O1", sku_ids=["X", "Y"]),
        Order(id="O2", sku_ids=["X"]),
    ]
    freq = compute_demand_frequency(orders)
    assert freq == {"X": 2, "Y": 1}


def test_classify_abc_known_distribution():
    # X: 80 picks, Y: 15 picks, Z: 5 picks -- exactly the textbook 80/15/5 split.
    freq = {"X": 80, "Y": 15, "Z": 5}
    result = classify_abc(freq)
    assert result["X"] == "A"
    assert result["Y"] == "B"
    assert result["Z"] == "C"


def test_classify_abc_cumulative_boundary_is_inclusive():
    # X=80, Y=20 (total 100): cumulative after X lands at *exactly* 80%.
    # The cutoff must be inclusive (<=80%), so X is "A", not pushed to "B".
    freq = {"X": 80, "Y": 20}
    result = classify_abc(freq)
    assert result["X"] == "A"


def test_classify_abc_empty_input():
    assert classify_abc({}) == {}
