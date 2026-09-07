"""Slotting policies: given SKUs, a warehouse, ABC classification, and
product affinity, decide which SKU goes in which location.

Capacity is a hard constraint throughout: every policy is a first-fit
bin-packing over each location's remaining volume capacity, and every
`assign()` returns (assignment, unassigned) so a policy that can't place
every SKU reports it honestly instead of silently overpacking a
location.
"""

import numpy as np

from .affinity import top_affinity_partners

_TIER_RANK = {"A": 0, "B": 1, "C": 2}


def _first_fit(sku, candidate_locations, remaining_capacity, seen):
    for loc in candidate_locations:
        if loc.id in seen:
            continue
        seen.add(loc.id)
        if remaining_capacity[loc.id] >= sku.volume:
            return loc
    return None


class RandomPolicy:
    """Baseline: no velocity or affinity awareness, only capacity is
    respected. Represents "whatever was empty when the SKU arrived"."""

    name = "random"

    def assign(self, skus, warehouse, classification, affinity_scores, demand_frequency, seed=42):
        rng = np.random.default_rng(seed)
        sku_order = list(skus)
        rng.shuffle(sku_order)
        locations = list(warehouse.locations)

        remaining_capacity = {loc.id: loc.capacity for loc in warehouse.locations}
        location_of = {}
        unassigned = []
        for sku in sku_order:
            shuffled_locs = list(locations)
            rng.shuffle(shuffled_locs)
            loc = _first_fit(sku, shuffled_locs, remaining_capacity, set())
            if loc is None:
                unassigned.append(sku.id)
                continue
            location_of[sku.id] = loc.id
            remaining_capacity[loc.id] -= sku.volume
        return location_of, unassigned


class ABCPolicy:
    """Pure velocity-based slotting: A-tier SKUs get first pick of the
    closest, highest-access locations; C-tier gets whatever's left.
    Ignores product affinity entirely -- this is the classic textbook
    approach `OptimizedPolicy` improves on."""

    name = "abc"

    def assign(self, skus, warehouse, classification, affinity_scores, demand_frequency):
        tiered = sorted(
            skus,
            key=lambda s: (_TIER_RANK.get(classification.get(s.id, "C"), 2), -demand_frequency.get(s.id, 0)),
        )
        preferred_locations = sorted(warehouse.locations, key=lambda l: (l.distance_from_dock, l.access != "high"))

        remaining_capacity = {loc.id: loc.capacity for loc in warehouse.locations}
        location_of = {}
        unassigned = []
        for sku in tiered:
            loc = _first_fit(sku, preferred_locations, remaining_capacity, set())
            if loc is None:
                unassigned.append(sku.id)
                continue
            location_of[sku.id] = loc.id
            remaining_capacity[loc.id] -= sku.volume
        return location_of, unassigned


class OptimizedPolicy:
    """Velocity-tiered assignment (same priority order as ABCPolicy), but
    for each SKU, first tries to place it near an already-placed
    high-affinity partner (same aisle, nearest bay) before falling back
    to the standard closest/high-access ordering. This directly targets
    the metric ABC ignores: co-picked items scattered across aisles cost
    extra cross-aisle travel every time they're picked together.
    """

    name = "optimized"

    def __init__(self, n_affinity_candidates: int = 3):
        self.n_affinity_candidates = n_affinity_candidates

    def assign(self, skus, warehouse, classification, affinity_scores, demand_frequency):
        tiered = sorted(
            skus,
            key=lambda s: (_TIER_RANK.get(classification.get(s.id, "C"), 2), -demand_frequency.get(s.id, 0)),
        )
        preferred_locations = sorted(warehouse.locations, key=lambda l: (l.distance_from_dock, l.access != "high"))
        locations_by_aisle = {}
        for loc in warehouse.locations:
            locations_by_aisle.setdefault(loc.aisle, []).append(loc)

        remaining_capacity = {loc.id: loc.capacity for loc in warehouse.locations}
        location_of = {}
        unassigned = []

        for sku in tiered:
            seen = set()
            candidates = []
            for partner_id in top_affinity_partners(sku.id, affinity_scores, n=self.n_affinity_candidates):
                partner_loc_id = location_of.get(partner_id)
                if partner_loc_id is None:
                    continue
                partner_loc = warehouse.by_id(partner_loc_id)
                same_aisle = sorted(
                    locations_by_aisle.get(partner_loc.aisle, []),
                    key=lambda l: abs(l.bay - partner_loc.bay),
                )
                candidates.extend(same_aisle)
            candidates.extend(preferred_locations)

            loc = _first_fit(sku, candidates, remaining_capacity, seen)
            if loc is None:
                unassigned.append(sku.id)
                continue
            location_of[sku.id] = loc.id
            remaining_capacity[loc.id] -= sku.volume
        return location_of, unassigned
