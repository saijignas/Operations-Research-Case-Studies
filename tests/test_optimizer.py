import pytest

from slotting.affinity import affinity_scores, build_cooccurrence
from slotting.classification import classify_abc, compute_demand_frequency
from slotting.data_generator import generate_affinity_groups, generate_orders, generate_skus, generate_warehouse
from slotting.optimizer import (
    compute_baseline,
    generate_weight_sweep,
    objective,
    simulated_annealing_search,
    sweep_weights,
)
from slotting.policies import OptimizedPolicy


@pytest.fixture(scope="module")
def small_scenario():
    # Deliberately small so the full test file (including several SA
    # searches) stays fast -- correctness of the search mechanics doesn't
    # need warehouse-scale data, just enough SKUs/locations for swaps and
    # aisle contention to be possible.
    skus, demand_weights = generate_skus(40, seed=1)
    groups = generate_affinity_groups([s.id for s in skus], seed=1)
    orders = generate_orders(skus, demand_weights, n_orders=150, affinity_groups=groups, seed=1)
    warehouse = generate_warehouse(n_aisles=4, bays_per_aisle=6, seed=1)
    skus_by_id = {s.id: s for s in skus}
    demand_frequency = compute_demand_frequency(orders)
    classification = classify_abc(demand_frequency)
    scores = affinity_scores(build_cooccurrence(orders), demand_frequency)
    initial_assignment, unassigned = OptimizedPolicy().assign(skus, warehouse, classification, scores, demand_frequency)
    assert unassigned == []
    baseline = compute_baseline(skus, warehouse, orders, skus_by_id)
    return {
        "skus": skus,
        "warehouse": warehouse,
        "orders": orders,
        "skus_by_id": skus_by_id,
        "initial_assignment": initial_assignment,
        "baseline": baseline,
    }


def test_objective_weighted_sum_matches_hand_computation():
    baseline = {"avg_travel_distance": 100.0, "avg_picking_time_seconds": 200.0, "congestion_rate": 2.0}
    metrics = {"avg_travel_distance": 50.0, "avg_picking_time_seconds": 100.0, "congestion_rate": 1.0}
    # Each term is metrics/baseline == 0.5 here; weights (0.2, 0.3, 0.5) -> Z = 0.2*0.5+0.3*0.5+0.5*0.5 = 0.5
    z = objective(metrics, (0.2, 0.3, 0.5), baseline)
    assert z == pytest.approx(0.5)


def test_objective_zero_baseline_congestion_falls_back_to_raw_rate():
    baseline = {"avg_travel_distance": 100.0, "avg_picking_time_seconds": 100.0, "congestion_rate": 0.0}
    metrics = {"avg_travel_distance": 100.0, "avg_picking_time_seconds": 100.0, "congestion_rate": 0.4}
    z = objective(metrics, (0.0, 0.0, 1.0), baseline)
    assert z == pytest.approx(0.4)


def test_generate_weight_sweep_endpoints_and_sum_to_one():
    weights = generate_weight_sweep(6)
    assert weights[0] == (0.5, 0.5, 0.0)
    assert weights[-1] == (0.0, 0.0, 1.0)
    for w_travel, w_time, w_congestion in weights:
        assert w_travel == w_time
        assert w_travel + w_time + w_congestion == pytest.approx(1.0)


def test_sa_search_never_returns_worse_than_the_starting_assignment(small_scenario):
    from slotting.metrics import compute_metrics

    starting_metrics = compute_metrics(
        small_scenario["orders"], small_scenario["initial_assignment"], small_scenario["warehouse"], small_scenario["skus_by_id"]
    )
    starting_z = objective(starting_metrics, (0.5, 0.5, 0.0), small_scenario["baseline"])

    outcome = simulated_annealing_search(
        small_scenario["skus"],
        small_scenario["warehouse"],
        small_scenario["orders"],
        weights=(0.5, 0.5, 0.0),
        baseline=small_scenario["baseline"],
        initial_assignment=small_scenario["initial_assignment"],
        n_iterations=60,
        seed=7,
    )
    assert outcome["objective"] <= starting_z + 1e-9


def test_sa_search_respects_capacity_constraints(small_scenario):
    outcome = simulated_annealing_search(
        small_scenario["skus"],
        small_scenario["warehouse"],
        small_scenario["orders"],
        weights=(0.3, 0.3, 0.4),
        baseline=small_scenario["baseline"],
        initial_assignment=small_scenario["initial_assignment"],
        n_iterations=60,
        seed=3,
    )
    used = {}
    for sku_id, loc_id in outcome["assignment"].items():
        used[loc_id] = used.get(loc_id, 0.0) + small_scenario["skus_by_id"][sku_id].volume
    for loc in small_scenario["warehouse"].locations:
        assert used.get(loc.id, 0.0) <= loc.capacity + 1e-9


def test_sa_search_swap_never_changes_the_set_of_assigned_skus(small_scenario):
    outcome = simulated_annealing_search(
        small_scenario["skus"],
        small_scenario["warehouse"],
        small_scenario["orders"],
        weights=(0.5, 0.5, 0.0),
        baseline=small_scenario["baseline"],
        initial_assignment=small_scenario["initial_assignment"],
        n_iterations=60,
        seed=11,
    )
    assert set(outcome["assignment"].keys()) == set(small_scenario["initial_assignment"].keys())


def test_congestion_favoring_weights_reduce_congestion_vs_pure_efficiency(small_scenario):
    # The core claim of the multi-objective layer: pushing weight toward
    # congestion should trade some travel/time efficiency for lower
    # congestion, not just relabel the same assignment.
    efficiency_run = simulated_annealing_search(
        small_scenario["skus"],
        small_scenario["warehouse"],
        small_scenario["orders"],
        weights=(0.5, 0.5, 0.0),
        baseline=small_scenario["baseline"],
        initial_assignment=small_scenario["initial_assignment"],
        n_iterations=150,
        initial_temperature=0.08,
        cooling_rate=0.98,
        seed=21,
    )
    congestion_run = simulated_annealing_search(
        small_scenario["skus"],
        small_scenario["warehouse"],
        small_scenario["orders"],
        weights=(0.0, 0.0, 1.0),
        baseline=small_scenario["baseline"],
        initial_assignment=small_scenario["initial_assignment"],
        n_iterations=150,
        initial_temperature=0.08,
        cooling_rate=0.98,
        seed=21,
    )
    assert congestion_run["metrics"]["congestion_rate"] < efficiency_run["metrics"]["congestion_rate"]


def test_sweep_weights_returns_one_result_per_weight_vector(small_scenario):
    weight_vectors = generate_weight_sweep(3)
    results = sweep_weights(
        small_scenario["skus"],
        small_scenario["warehouse"],
        small_scenario["orders"],
        weight_vectors,
        small_scenario["initial_assignment"],
        small_scenario["baseline"],
        n_iterations=30,
    )
    assert len(results) == 3
    assert [r["weights"] for r in results] == weight_vectors
