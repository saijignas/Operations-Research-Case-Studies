import pytest

from slotting.affinity import affinity_scores, build_cooccurrence
from slotting.classification import classify_abc, compute_demand_frequency
from slotting.data_generator import generate_affinity_groups, generate_orders, generate_skus, generate_warehouse
from slotting.policies import ABCPolicy, OptimizedPolicy, RandomPolicy


@pytest.fixture(scope="module")
def scenario():
    skus, demand_weights = generate_skus(200)
    groups = generate_affinity_groups([s.id for s in skus])
    orders = generate_orders(skus, demand_weights, n_orders=1000, affinity_groups=groups)
    warehouse = generate_warehouse(n_aisles=12, bays_per_aisle=15)
    demand_frequency = compute_demand_frequency(orders)
    classification = classify_abc(demand_frequency)
    scores = affinity_scores(build_cooccurrence(orders), demand_frequency)
    return {
        "skus": skus,
        "warehouse": warehouse,
        "classification": classification,
        "scores": scores,
        "demand_frequency": demand_frequency,
        "groups": groups,
    }


def _assert_capacity_respected(assignment, skus_by_id, warehouse):
    used = {}
    for sku_id, loc_id in assignment.items():
        used[loc_id] = used.get(loc_id, 0.0) + skus_by_id[sku_id].volume
    for loc in warehouse.locations:
        assert used.get(loc.id, 0.0) <= loc.capacity + 1e-9, f"{loc.id} oversubscribed"


@pytest.mark.parametrize("policy_cls", [RandomPolicy, ABCPolicy, OptimizedPolicy])
def test_every_policy_respects_capacity_constraints(scenario, policy_cls):
    skus_by_id = {s.id: s for s in scenario["skus"]}
    policy = policy_cls()
    assignment, unassigned = policy.assign(
        scenario["skus"], scenario["warehouse"], scenario["classification"], scenario["scores"], scenario["demand_frequency"]
    )
    _assert_capacity_respected(assignment, skus_by_id, scenario["warehouse"])
    # This scenario is sized so every SKU fits somewhere -- unassigned
    # would mean the policy failed to bin-pack, not that the warehouse is
    # too small (total capacity is generated to comfortably exceed total
    # SKU volume).
    assert unassigned == []


def test_abc_policy_places_a_tier_closer_than_c_tier_on_average(scenario):
    policy = ABCPolicy()
    assignment, _ = policy.assign(
        scenario["skus"], scenario["warehouse"], scenario["classification"], scenario["scores"], scenario["demand_frequency"]
    )
    by_id = {loc.id: loc for loc in scenario["warehouse"].locations}

    a_distances = [
        by_id[assignment[sku_id]].distance_from_dock
        for sku_id, tier in scenario["classification"].items()
        if tier == "A" and sku_id in assignment
    ]
    c_distances = [
        by_id[assignment[sku_id]].distance_from_dock
        for sku_id, tier in scenario["classification"].items()
        if tier == "C" and sku_id in assignment
    ]
    assert a_distances and c_distances
    assert (sum(a_distances) / len(a_distances)) < (sum(c_distances) / len(c_distances))


def test_optimized_colocates_affinity_partners_more_than_abc(scenario):
    abc_assignment, _ = ABCPolicy().assign(
        scenario["skus"], scenario["warehouse"], scenario["classification"], scenario["scores"], scenario["demand_frequency"]
    )
    opt_assignment, _ = OptimizedPolicy().assign(
        scenario["skus"], scenario["warehouse"], scenario["classification"], scenario["scores"], scenario["demand_frequency"]
    )
    by_id = {loc.id: loc for loc in scenario["warehouse"].locations}

    def same_aisle_fraction(assignment):
        same_aisle = 0
        total = 0
        for group in scenario["groups"]:
            placed = [sku for sku in group if sku in assignment]
            for i, a in enumerate(placed):
                for b in placed[i + 1 :]:
                    total += 1
                    if by_id[assignment[a]].aisle == by_id[assignment[b]].aisle:
                        same_aisle += 1
        return same_aisle / total if total else 0.0

    assert same_aisle_fraction(opt_assignment) > same_aisle_fraction(abc_assignment)
