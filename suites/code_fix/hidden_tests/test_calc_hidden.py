"""Hidden pytest grading suite for code-fix-01 (never shown to evaluated agents)."""

import pytest

from calc import moving_average


def test_moving_average_exact_length():
    assert moving_average([1.0, 2.0, 3.0, 4.0], 2) == [1.5, 2.5, 3.5]


def test_moving_average_single_window():
    assert moving_average([10.0, 20.0], 2) == [15.0]


def test_moving_average_invalid_window():
    with pytest.raises(ValueError):
        moving_average([1.0, 2.0], 0)
