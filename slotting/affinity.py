"""Product affinity: which SKUs are frequently picked together.

Built as a market-basket co-occurrence count over order history, then
normalized into a lift-like score so two very high-volume SKUs that
merely happen to both be popular don't get flagged as "affine" just
because they each appear often -- affinity should mean they co-occur
*more than chance* given their individual demand, not just that both are
common.
"""

from collections import defaultdict


def build_cooccurrence(orders: list) -> dict:
    """{sku_id: {other_sku_id: co_occurrence_count}}"""
    cooccurrence = defaultdict(lambda: defaultdict(int))
    for order in orders:
        skus = order.sku_ids
        for i, a in enumerate(skus):
            for b in skus[i + 1 :]:
                cooccurrence[a][b] += 1
                cooccurrence[b][a] += 1
    return {k: dict(v) for k, v in cooccurrence.items()}


def affinity_scores(cooccurrence: dict, demand_frequency: dict) -> dict:
    """Normalized affinity: co_occurrence(a, b) / min(demand[a], demand[b]).

    This yields a 0-1-ish score: 1.0 means "whenever the rarer of the two
    is picked, the other is almost always in the same order" -- a much
    stronger affinity signal than a raw co-occurrence count, which is
    dominated by how popular each SKU independently is.
    """
    scores = defaultdict(dict)
    for a, partners in cooccurrence.items():
        for b, count in partners.items():
            denom = min(demand_frequency.get(a, 1), demand_frequency.get(b, 1))
            scores[a][b] = count / denom if denom else 0.0
    return {k: dict(v) for k, v in scores.items()}


def top_affinity_partners(sku_id: str, scores: dict, n: int = 5) -> list:
    """Highest-affinity partner SKU ids for `sku_id`, descending."""
    partners = scores.get(sku_id, {})
    ranked = sorted(partners.items(), key=lambda kv: kv[1], reverse=True)
    return [sku for sku, _ in ranked[:n]]
