"""Pick-route distance for a single order.

Real warehouses don't solve an exact TSP per order -- they use routing
heuristics like "S-shape" traversal (documented in warehouse operations
literature, e.g. Roodbergen & de Koster). This implements a simplified
return-trip variant: the picker walks the main cross-aisle out to the
farthest aisle that has an item in this order and back, and for each
aisle visited, walks in to the deepest required bay and back out. It's a
deliberate simplification (not full serpentine exit-the-far-end
routing) -- documented in the README's Known Limitations, not glossed
over.
"""

from .models import AISLE_SPACING, BAY_SPACING


def route_distance(location_ids: list, warehouse) -> float:
    if not location_ids:
        return 0.0

    deepest_bay_per_aisle = {}
    for loc_id in location_ids:
        loc = warehouse.by_id(loc_id)
        deepest_bay_per_aisle[loc.aisle] = max(deepest_bay_per_aisle.get(loc.aisle, 0), loc.bay)

    max_aisle = max(deepest_bay_per_aisle)
    cross_aisle_travel = 2 * max_aisle * AISLE_SPACING
    in_aisle_travel = sum(2 * bay * BAY_SPACING for bay in deepest_bay_per_aisle.values())
    return cross_aisle_travel + in_aisle_travel
