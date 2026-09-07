from slotting.models import Location, Order, SKU, Warehouse
from slotting.simulation import congestion_rate, order_picking_time, simulate, storage_utilization, throughput_orders_per_hour


def _warehouse():
    return Warehouse(
        locations=[
            Location(id="A01-B01", aisle=1, bay=1, distance_from_dock=13.0, access="high", capacity=10),
            Location(id="A02-B01", aisle=2, bay=1, distance_from_dock=23.0, access="high", capacity=10),
        ]
    )


def test_single_picker_never_reports_congestion_even_if_aisles_repeat():
    # Same picker visiting the same aisle back-to-back must not count as
    # "congestion" -- contention is specifically about *different*
    # pickers competing for the same aisle at the same time.
    wh = _warehouse()
    orders = [Order(id="O1", sku_ids=["S1"]), Order(id="O2", sku_ids=["S2"])]
    assignment = {"S1": "A01-B01", "S2": "A01-B01"}
    sim = simulate(orders, assignment, wh, n_pickers=1)
    assert congestion_rate(sim["aisle_intervals"]) == 0.0


def test_two_concurrent_pickers_same_aisle_same_start_produces_congestion():
    wh = _warehouse()
    orders = [Order(id="O1", sku_ids=["S1"]), Order(id="O2", sku_ids=["S2"])]
    assignment = {"S1": "A01-B01", "S2": "A01-B01"}  # both orders hit aisle 1
    sim = simulate(orders, assignment, wh, n_pickers=2)
    # Both pickers start at clock 0 and both touch aisle 1 for their full
    # (identical) duration -> exactly one overlapping pair out of two visits.
    assert congestion_rate(sim["aisle_intervals"]) == 0.5


def test_congestion_is_zero_when_pickers_never_share_an_aisle():
    wh = _warehouse()
    orders = [Order(id="O1", sku_ids=["S1"]), Order(id="O2", sku_ids=["S2"])]
    assignment = {"S1": "A01-B01", "S2": "A02-B01"}  # different aisles
    sim = simulate(orders, assignment, wh, n_pickers=2)
    assert congestion_rate(sim["aisle_intervals"]) == 0.0


def test_order_picking_time_combines_travel_and_per_item_pick_time():
    wh = _warehouse()
    order = Order(id="O1", sku_ids=["S1"])
    assignment = {"S1": "A01-B01"}
    distance, duration = order_picking_time(order, assignment, wh, walking_speed=2.0, pick_time_per_item=5.0)
    # distance for aisle=1,bay=1: cross 2*1*10=20, in-aisle 2*1*3=6 -> 26
    assert distance == 26.0
    assert duration == 26.0 / 2.0 + 5.0 * 1


def test_order_picking_time_skips_unassigned_skus():
    wh = _warehouse()
    order = Order(id="O1", sku_ids=["S1", "ghost-sku"])
    assignment = {"S1": "A01-B01"}
    distance, duration = order_picking_time(order, assignment, wh, walking_speed=2.0, pick_time_per_item=5.0)
    assert distance == 26.0
    assert duration == 26.0 / 2.0 + 5.0 * 1  # only 1 item counted, not 2


def test_throughput_uses_slowest_picker_as_wall_clock():
    assert throughput_orders_per_hour([3600.0, 1800.0], n_orders=10) == 10 / 1.0


def test_throughput_zero_when_no_time_elapsed():
    assert throughput_orders_per_hour([], n_orders=0) == 0.0


def test_storage_utilization_ratio():
    wh = _warehouse()  # total capacity 20
    skus_by_id = {"S1": SKU(id="S1", volume=4.0), "S2": SKU(id="S2", volume=6.0)}
    assignment = {"S1": "A01-B01", "S2": "A02-B01"}
    assert storage_utilization(assignment, skus_by_id, wh) == 10.0 / 20.0
