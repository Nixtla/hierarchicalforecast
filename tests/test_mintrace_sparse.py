import numpy as np
import pytest
from scipy import sparse

from hierarchicalforecast.methods import MinTraceSparse


@pytest.mark.parametrize("method", ["ols", "wls_struct", "wls_var"])
def test_mintrace_sparse_matches_weighted_least_squares_at_small_scales(method):
    # Region and product aggregates form a grouped (non-tree) hierarchy.
    summing = np.concatenate(
        [
            np.ones((1, 4)),
            [[1, 1, 0, 0], [0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1]],
            np.eye(4),
        ]
    )
    rng = np.random.default_rng(42)
    y_hat = rng.normal(size=(9, 3)) * [1e-9, 1.0, 0.0]
    insample = rng.normal(size=(9, 12)) * np.geomspace(0.01, 10, 9)[:, None]
    zeros = np.zeros_like(insample)
    variance = {
        "ols": np.ones(9),
        "wls_struct": summing.sum(axis=1),
        "wls_var": insample.var(axis=1, ddof=1),
    }[method]
    weights = np.sqrt(variance)[:, None]
    bottom = np.linalg.lstsq(summing / weights, y_hat / weights, rcond=None)[0]
    reconciler = MinTraceSparse(method)
    result = reconciler.fit_predict(
        sparse.csr_matrix(summing), y_hat, y_insample=insample, y_hat_insample=zeros
    )["mean"]
    np.testing.assert_allclose(result[:, 0], (summing @ bottom)[:, 0], atol=1e-17)
    np.testing.assert_allclose(result[:, 1:], (summing @ bottom)[:, 1:], atol=1e-8)


def test_mintrace_sparse_weighted_integer_summing_matrix():
    # Squaring the first weight in int8 would overflow.
    summing = sparse.csr_matrix([[20], [1]], dtype=np.int8)
    y_hat = np.array([[1.0], [2.0]])
    result = MinTraceSparse("ols").fit_predict(summing, y_hat)["mean"]
    np.testing.assert_allclose(result, np.array([[20.0], [1.0]]) * (22 / 401))


def test_mintrace_sparse_reports_failed_solves(monkeypatch):
    def did_not_converge(operator, rhs, **kwargs):
        return np.zeros_like(rhs), 5

    monkeypatch.setattr(sparse.linalg, "cg", did_not_converge)
    with pytest.raises(RuntimeError, match="MinTraceSparse.*did not converge"):
        MinTraceSparse("ols").fit_predict(sparse.eye(2, format="csr"), np.ones((2, 1)))
