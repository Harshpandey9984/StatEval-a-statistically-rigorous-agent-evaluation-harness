"""Statistical tier grouping based on Holm-adjusted pairwise p-values."""

from __future__ import annotations


def _lookup_p(
    adjusted_p: dict[tuple[str, str], float],
    a: str,
    b: str,
) -> float:
    if (a, b) in adjusted_p:
        return adjusted_p[(a, b)]
    if (b, a) in adjusted_p:
        return adjusted_p[(b, a)]
    raise KeyError(f"Missing pairwise adjusted p-value for ({a!r}, {b!r})")


def tiers(
    scores: dict[str, float],
    adjusted_p: dict[tuple[str, str], float],
    alpha: float = 0.05,
) -> list[list[str]]:
    """Assign agents into statistical tiers.

    Algorithm:
    1. Rank remaining agents descending by score.
    2. Tier t consists of the top remaining agent plus all remaining agents NOT
       significantly worse than it (adjusted p >= alpha).
    3. Remove tier t and repeat until no agents remain.

    Caveat: Statistical ties are not transitive, and p >= alpha indicates insufficient
    evidence to separate agents rather than proof of equality.
    """
    if not scores:
        return []

    remaining = sorted(scores.keys(), key=lambda aid: (-scores[aid], aid))
    groups: list[list[str]] = []

    while remaining:
        leader = remaining[0]
        tier = [leader]
        for candidate in remaining[1:]:
            p_val = _lookup_p(adjusted_p, leader, candidate)
            if p_val >= alpha:
                tier.append(candidate)
        groups.append(tier)
        tier_set = set(tier)
        remaining = [aid for aid in remaining if aid not in tier_set]

    return groups
