from slotting.affinity import affinity_scores, build_cooccurrence, top_affinity_partners
from slotting.models import Order


def test_build_cooccurrence_counts_pairs_symmetrically():
    orders = [
        Order(id="O1", sku_ids=["A", "B", "C"]),
        Order(id="O2", sku_ids=["A", "B"]),
    ]
    cooc = build_cooccurrence(orders)
    assert cooc["A"]["B"] == 2
    assert cooc["B"]["A"] == 2
    assert cooc["A"]["C"] == 1
    assert cooc["B"].get("C", 0) == 1


def test_affinity_score_normalizes_by_rarer_partner_demand():
    # A and B co-occur in every one of A's 10 appearances; B appears 100
    # times total (mostly without A). The score should reflect "whenever
    # the rarer SKU (A) shows up, B is basically always there" -- i.e.
    # normalized by min(demand), which makes the score symmetric by
    # construction (min(a,b) == min(b,a)): affinity is a property of the
    # pair, not a directional "does A imply B" measure.
    cooc = {"A": {"B": 10}, "B": {"A": 10}}
    demand = {"A": 10, "B": 100}
    scores = affinity_scores(cooc, demand)
    assert scores["A"]["B"] == 1.0
    assert scores["B"]["A"] == 1.0


def test_top_affinity_partners_orders_descending():
    scores = {"X": {"A": 0.2, "B": 0.9, "C": 0.5}}
    assert top_affinity_partners("X", scores, n=2) == ["B", "C"]


def test_top_affinity_partners_unknown_sku_returns_empty():
    assert top_affinity_partners("nonexistent", {}, n=3) == []
