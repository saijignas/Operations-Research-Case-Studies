from slotting.models import Location, Warehouse
from slotting.routing import route_distance


def _warehouse(locations):
    return Warehouse(locations=locations)


def test_route_distance_empty_order_is_zero():
    wh = _warehouse([Location(id="A", aisle=1, bay=1, distance_from_dock=13.0, access="high", capacity=5)])
    assert route_distance([], wh) == 0.0


def test_route_distance_single_location_hand_computed():
    # aisle=2, bay=3: cross-aisle 2*2*10=40, in-aisle 2*3*3=18 -> 58.
    wh = _warehouse([Location(id="A02-B03", aisle=2, bay=3, distance_from_dock=26.0, access="low", capacity=5)])
    assert route_distance(["A02-B03"], wh) == 58.0


def test_route_distance_multiple_aisles_uses_deepest_bay_per_aisle():
    # aisle 1 bay 5, aisle 2 bay 2: cross-aisle 2*2*10=40,
    # in-aisle (2*5*3) + (2*2*3) = 30 + 12 = 42 -> 82 total.
    locs = [
        Location(id="A01-B05", aisle=1, bay=5, distance_from_dock=25.0, access="low", capacity=5),
        Location(id="A02-B02", aisle=2, bay=2, distance_from_dock=26.0, access="high", capacity=5),
    ]
    wh = _warehouse(locs)
    assert route_distance(["A01-B05", "A02-B02"], wh) == 82.0


def test_route_distance_uses_deepest_bay_not_sum_of_bays_in_same_aisle():
    # Two picks in the SAME aisle (1) at bays 2 and 7: the picker only
    # needs to reach the deepest one (7), not both round trips.
    locs = [
        Location(id="A01-B02", aisle=1, bay=2, distance_from_dock=16.0, access="high", capacity=5),
        Location(id="A01-B07", aisle=1, bay=7, distance_from_dock=31.0, access="low", capacity=5),
    ]
    wh = _warehouse(locs)
    # cross-aisle 2*1*10=20, in-aisle 2*7*3=42 -> 62
    assert route_distance(["A01-B02", "A01-B07"], wh) == 62.0
