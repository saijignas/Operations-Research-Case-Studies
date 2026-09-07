from slotting.classification import compute_demand_frequency
from slotting.data_generator import generate_affinity_groups, generate_orders, generate_skus, generate_warehouse


def test_generate_skus_is_deterministic_for_a_given_seed():
    skus_a, weights_a = generate_skus(50, seed=7)
    skus_b, weights_b = generate_skus(50, seed=7)
    assert [s.id for s in skus_a] == [s.id for s in skus_b]
    assert list(weights_a) == list(weights_b)


def test_generate_warehouse_access_tier_matches_bay_threshold():
    wh = generate_warehouse(n_aisles=2, bays_per_aisle=6, high_access_bay_threshold=3)
    for loc in wh.locations:
        expected = "high" if loc.bay <= 3 else "low"
        assert loc.access == expected


def test_generate_warehouse_distance_increases_with_aisle_and_bay():
    wh = generate_warehouse(n_aisles=3, bays_per_aisle=3)
    by_id = {l.id: l for l in wh.locations}
    assert by_id["A01-B01"].distance_from_dock < by_id["A02-B01"].distance_from_dock
    assert by_id["A01-B01"].distance_from_dock < by_id["A01-B02"].distance_from_dock


def test_generated_demand_is_pareto_skewed_80_20():
    skus, demand_weights = generate_skus(200, seed=42)
    groups = generate_affinity_groups([s.id for s in skus], seed=42)
    orders = generate_orders(skus, demand_weights, n_orders=5000, affinity_groups=groups, seed=42)
    freq = compute_demand_frequency(orders)

    ranked = sorted(freq.values(), reverse=True)
    total = sum(ranked)
    top_20_pct_count = max(1, len(ranked) // 5)
    top_20_share = sum(ranked[:top_20_pct_count]) / total
    # Not asserting an exact 80% -- just that it's meaningfully skewed,
    # not a uniform distribution (which would give top-20% ~= 20%).
    assert top_20_share > 0.5


def test_generate_orders_is_deterministic_and_order_stable_for_a_given_seed():
    # Basket construction must preserve a fixed, seed-determined order
    # (not a raw set(), whose iteration order depends on process-random
    # string hashing) -- otherwise downstream affinity tie-breaking
    # becomes non-reproducible across process runs despite a fixed seed.
    skus, demand_weights = generate_skus(80, seed=9)
    groups = generate_affinity_groups([s.id for s in skus], seed=9)
    orders_a = generate_orders(skus, demand_weights, n_orders=300, affinity_groups=groups, seed=9)
    orders_b = generate_orders(skus, demand_weights, n_orders=300, affinity_groups=groups, seed=9)
    assert [o.sku_ids for o in orders_a] == [o.sku_ids for o in orders_b]
    for order in orders_a:
        assert len(order.sku_ids) == len(set(order.sku_ids))  # no duplicate SKUs in a basket


def test_affinity_groups_are_disjoint_and_within_size():
    skus, _ = generate_skus(100, seed=3)
    groups = generate_affinity_groups([s.id for s in skus], group_size=4, seed=3)
    seen = set()
    for group in groups:
        assert 2 <= len(group) <= 4
        assert not (seen & set(group))
        seen.update(group)
