"""ABC (Pareto) demand-velocity classification.

Standard industry thresholds: rank SKUs by pick frequency descending,
then bucket by cumulative share of total demand -- A up to 80%, B up to
95%, C the remainder. This is textbook operations-research (the 80/20
rule), not tied to any one implementation.
"""


def compute_demand_frequency(orders: list) -> dict:
    """Pick frequency per SKU: how many order lines mention it."""
    freq = {}
    for order in orders:
        for sku_id in order.sku_ids:
            freq[sku_id] = freq.get(sku_id, 0) + 1
    return freq


def classify_abc(demand_frequency: dict, a_cutoff: float = 0.80, b_cutoff: float = 0.95) -> dict:
    """Return {sku_id: "A"|"B"|"C"} from a {sku_id: pick_count} mapping."""
    total = sum(demand_frequency.values())
    if total == 0:
        return {sku_id: "C" for sku_id in demand_frequency}

    ranked = sorted(demand_frequency.items(), key=lambda kv: kv[1], reverse=True)
    classification = {}
    cumulative = 0
    for sku_id, count in ranked:
        cumulative += count
        share = cumulative / total
        if share <= a_cutoff:
            classification[sku_id] = "A"
        elif share <= b_cutoff:
            classification[sku_id] = "B"
        else:
            classification[sku_id] = "C"
    return classification
