"""Sample buggy module for Phase 2 code_fix task."""


def moving_average(values: list[float], window: int) -> list[float]:
    if window <= 0:
        raise ValueError("window must be positive")
    # Intentional off-by-one bug for code_fix task demonstration
    return [sum(values[i : i + window]) / window for i in range(len(values) - window)]
