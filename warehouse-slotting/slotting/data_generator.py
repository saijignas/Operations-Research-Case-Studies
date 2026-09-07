"""Synthetic warehouse data generation.

Real slotting research (and the 80/20 rule cited across warehousing
literature) motivates a Pareto-skewed demand distribution: a small
fraction of SKUs account for most picks. `generate_skus` produces exactly
that skew. `generate_orders` builds order baskets by sampling SKUs
weighted by demand, then reinforces a handful of explicit "affinity
groups" (SKUs frequently bought together, e.g. a phone + case + charger)
so the product-affinity signal is real and testable rather than
incidental noise.
"""

import numpy as np

from .models import AISLE_SPACING, BAY_SPACING, SKU, Location, Order, Warehouse


def generate_skus(n_skus: int, seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    demand_weights = rng.pareto(a=1.5, size=n_skus) + 0.1
    volumes = rng.uniform(0.5, 5.0, size=n_skus)
    skus = [SKU(id=f"SKU{i:04d}", volume=round(float(volumes[i]), 2)) for i in range(n_skus)]
    return skus, demand_weights


def generate_affinity_groups(sku_ids: list, group_size: int = 4, n_groups: int = None, seed: int = 42) -> list:
    """Cluster SKUs into small groups that will be biased to co-occur in
    orders, simulating real product affinity (accessories bundles, etc.)."""
    rng = np.random.default_rng(seed)
    shuffled = list(sku_ids)
    rng.shuffle(shuffled)
    if n_groups is None:
        n_groups = max(1, len(sku_ids) // (group_size * 3))
    groups = []
    for g in range(n_groups):
        start = g * group_size
        groups.append(shuffled[start : start + group_size])
    return [g for g in groups if len(g) >= 2]


def generate_orders(
    skus: list,
    demand_weights,
    n_orders: int,
    affinity_groups: list,
    items_per_order: tuple = (1, 5),
    affinity_bias: float = 0.5,
    seed: int = 42,
) -> list:
    """Generate order baskets. Each order draws a demand-weighted random
    SKU, then with probability `affinity_bias` pulls the rest of the
    basket from that SKU's affinity group (if it belongs to one) instead
    of pure random sampling -- this is what makes co-occurrence counts in
    `affinity.py` meaningful rather than uniform noise."""
    rng = np.random.default_rng(seed)
    sku_ids = [s.id for s in skus]
    weights = demand_weights / demand_weights.sum()

    group_of = {}
    for group in affinity_groups:
        for sku_id in group:
            group_of[sku_id] = group

    orders = []
    for i in range(n_orders):
        size = int(rng.integers(items_per_order[0], items_per_order[1] + 1))
        anchor = rng.choice(sku_ids, p=weights)
        # A plain set here would give this order's sku_ids a hash-order
        # (process-random in CPython for str) rather than an insertion
        # order, which leaks into affinity tie-breaking downstream and
        # makes OptimizedPolicy non-reproducible across runs despite the
        # fixed seed. Track membership with `seen` but preserve order in
        # `basket`, a plain list.
        seen = {anchor}
        basket = [anchor]
        if anchor in group_of and rng.random() < affinity_bias:
            candidates = [s for s in group_of[anchor] if s != anchor]
            rng.shuffle(candidates)
            for candidate in candidates[: size - 1]:
                if candidate not in seen:
                    seen.add(candidate)
                    basket.append(candidate)
        while len(basket) < size:
            candidate = str(rng.choice(sku_ids, p=weights))
            if candidate not in seen:
                seen.add(candidate)
                basket.append(candidate)
        orders.append(Order(id=f"ORD{i:05d}", sku_ids=basket))
    return orders


def generate_warehouse(n_aisles: int, bays_per_aisle: int, high_access_bay_threshold: int = 3, seed: int = 42) -> Warehouse:
    """Lay out a grid warehouse: `n_aisles` aisles branching off a single
    dock at aisle 0, each with `bays_per_aisle` bays. Distance from dock is
    Manhattan-style (walk down the aisle, then into the bay), which is
    what `routing.py`'s serpentine heuristic assumes. Bays near the aisle
    mouth (bay <= `high_access_bay_threshold`) are "high access" (golden
    zone: reachable without walking deep into the aisle or using a
    ladder); deeper bays are "low access" -- a simplification standing in
    for the real-world mix of depth and shelf height.
    """
    rng = np.random.default_rng(seed)
    locations = []
    for aisle in range(1, n_aisles + 1):
        for bay in range(1, bays_per_aisle + 1):
            distance = aisle * AISLE_SPACING + bay * BAY_SPACING
            access = "high" if bay <= high_access_bay_threshold else "low"
            capacity = round(float(rng.uniform(4.0, 12.0)), 2)
            locations.append(
                Location(
                    id=f"A{aisle:02d}-B{bay:02d}",
                    aisle=aisle,
                    bay=bay,
                    distance_from_dock=distance,
                    access=access,
                    capacity=capacity,
                )
            )
    return Warehouse(locations=locations)
