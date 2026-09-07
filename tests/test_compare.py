import pytest

from slotting.compare import run_comparison
from slotting.data_generator import generate_affinity_groups, generate_orders, generate_skus, generate_warehouse


def _scenario():
    skus, demand_weights = generate_skus(300, seed=42)
    groups = generate_affinity_groups([s.id for s in skus], seed=42)
    orders = generate_orders(skus, demand_weights, n_orders=2000, affinity_groups=groups, seed=42)
    warehouse = generate_warehouse(n_aisles=15, bays_per_aisle=20, seed=42)
    return skus, warehouse, orders


def test_optimized_beats_abc_beats_random_on_travel_distance_and_picking_time():
    skus, warehouse, orders = _scenario()
    results = run_comparison(skus, warehouse, orders, n_pickers=5)

    assert results["random"]["avg_travel_distance"] > results["abc"]["avg_travel_distance"] > results["optimized"]["avg_travel_distance"]
    assert (
        results["random"]["avg_picking_time_seconds"]
        > results["abc"]["avg_picking_time_seconds"]
        > results["optimized"]["avg_picking_time_seconds"]
    )


def test_optimized_beats_abc_beats_random_on_throughput():
    skus, warehouse, orders = _scenario()
    results = run_comparison(skus, warehouse, orders, n_pickers=5)

    assert (
        results["random"]["throughput_orders_per_hour"]
        < results["abc"]["throughput_orders_per_hour"]
        < results["optimized"]["throughput_orders_per_hour"]
    )


def test_no_policy_leaves_skus_unassigned_at_this_scale():
    skus, warehouse, orders = _scenario()
    results = run_comparison(skus, warehouse, orders, n_pickers=5)
    for policy_name in ("random", "abc", "optimized"):
        assert results[policy_name]["unassigned_count"] == 0


def test_storage_utilization_identical_when_every_sku_is_placed():
    # Utilization = volume used / total capacity. If every policy places
    # every SKU (asserted above), utilization is a property of the SKU
    # set and warehouse, not of the placement strategy -- it should be
    # identical across policies. This is a real, documented finding, not
    # a bug: layout changes *where* volume sits, not *how much* is used.
    #
    # Compared with a tolerance, not exact equality: each policy sums the
    # same volumes in a different order, and floating-point addition
    # isn't associative -- exact equality was passing by coincidence on
    # one platform/Python build and failing on another (differing in the
    # 15th significant digit) for a value that's mathematically identical.
    skus, warehouse, orders = _scenario()
    results = run_comparison(skus, warehouse, orders, n_pickers=5)
    utilizations = [results[p]["storage_utilization"] for p in ("random", "abc", "optimized")]
    reference = utilizations[0]
    for u in utilizations[1:]:
        assert u == pytest.approx(reference)
