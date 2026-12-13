"""Token-to-USD pricing calculator."""

from __future__ import annotations


def compute_cost_usd(
    model: str,
    input_tokens: int,
    output_tokens: int,
    pricing: dict[str, dict[str, float]],
) -> float:
    """Compute USD cost from token counts using a pricing lookup table."""
    entry = pricing.get(model)
    if entry is None:
        # Try prefix match if dated snapshot suffix is present
        for key, val in pricing.items():
            if model.startswith(key) or key.startswith(model):
                entry = val
                break
    if entry is None:
        return 0.0
    in_cost = (input_tokens / 1_000_000.0) * float(entry.get("input_per_1m_usd", 0.0))
    out_cost = (output_tokens / 1_000_000.0) * float(entry.get("output_per_1m_usd", 0.0))
    return round(in_cost + out_cost, 8)
