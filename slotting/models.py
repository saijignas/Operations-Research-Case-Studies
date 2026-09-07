"""Core domain types for the slotting simulation.

Capacity is modeled in volume units rather than "one SKU per slot": a
location can hold multiple low-volume SKUs up to its capacity, which is
what makes capacity constraints a real bin-packing concern for the
policies in `policies.py` rather than a trivial 1:1 assignment.
"""

from dataclasses import dataclass, field

# Warehouse layout constants shared by data generation and routing: walking
# past one aisle mouth along the main cross-aisle costs AISLE_SPACING,
# walking one bay deeper into an aisle costs BAY_SPACING.
AISLE_SPACING = 10.0
BAY_SPACING = 3.0


@dataclass
class SKU:
    id: str
    volume: float
    category: str = ""


@dataclass
class Location:
    id: str
    aisle: int
    bay: int
    distance_from_dock: float
    access: str  # "high" (golden zone) or "low" (harder to reach / farther)
    capacity: float


@dataclass
class Order:
    id: str
    sku_ids: list = field(default_factory=list)


@dataclass
class Warehouse:
    locations: list

    def by_id(self, location_id):
        for loc in self.locations:
            if loc.id == location_id:
                return loc
        raise KeyError(location_id)
