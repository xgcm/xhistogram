import numpy as np
import pytest

from ..core import _regular_bin_indices, _searchsorted_inclusive, histogram


@pytest.mark.parametrize("data_dtype", ["float32", "float64"])
@pytest.mark.parametrize("edge_dtype", ["float32", "float64"])
@pytest.mark.parametrize("offset", [0.0, -13.7])
def test_uniform_edges_and_adjacent_values(data_dtype, edge_dtype, offset):
    edges = np.linspace(offset, offset + 32.91, 182, dtype=edge_dtype)
    exact = edges.astype(data_dtype)
    adjacent = np.concatenate(
        (
            exact,
            np.nextafter(exact, np.array(-np.inf, dtype=data_dtype)),
            np.nextafter(exact, np.array(np.inf, dtype=data_dtype)),
            [np.nan, -np.inf, np.inf],
        )
    ).astype(data_dtype)
    values = np.tile(adjacent, 137).reshape(137, -1)
    expected = np.searchsorted(edges, values, side="right")
    expected[values == edges[-1]] -= 1
    np.testing.assert_array_equal(_searchsorted_inclusive(values, edges), expected)


@pytest.mark.parametrize("shift", [0.24, 0.26, 0.75])
def test_perturbed_edges_match_weighted_histogram(shift):
    edges = np.arange(65, dtype=float)
    edges[1:-1:2] += shift
    values = np.tile(
        np.concatenate((edges, np.nextafter(edges, -np.inf), [np.nan, -1, 65])), 557
    )
    weights = np.arange(len(values)) % 17 - 5
    result, _ = histogram(values, bins=[edges], weights=weights)
    expected, _ = np.histogram(values, bins=edges, weights=weights)
    np.testing.assert_array_equal(result, expected)


def test_tiny_values_with_strict_floating_point_errors():
    edges = np.linspace(0.0, 10000.0, 65)
    tiny = np.nextafter(0.0, 1.0)
    values = np.linspace(0.0, 10000.0, 65536)
    values[::11] = tiny
    values[1::11] = -tiny
    values[2::11] = np.nan
    values[3::73] = np.inf
    expected = np.searchsorted(edges, values, side="right")
    expected[values == edges[-1]] -= 1
    with np.errstate(all="raise"):
        result = _regular_bin_indices(values, edges)
        assert result is not None
        np.testing.assert_array_equal(result, expected)
