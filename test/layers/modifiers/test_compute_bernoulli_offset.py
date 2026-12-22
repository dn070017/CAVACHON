"""Unit tests for cavachon.layers.modifiers.compute_bernoulli_offset."""

import numpy as np
import pytest
import tensorflow as tf

from cavachon.layers.modifiers.compute_bernoulli_offset import ComputeBernoulliOffset

X = np.array([[1.0, 0.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]], dtype=np.float32)


def test_offset_is_log_fraction_of_nonzero_and_data_unchanged():
    out = ComputeBernoulliOffset("atac_matrix")({"atac_matrix": tf.constant(X)})
    np.testing.assert_allclose(out["atac_matrix"].numpy(), X)
    # an empty row counts as one non-zero feature, so it stays finite
    np.testing.assert_allclose(
        out["atac_matrix_offset"].numpy(), np.log([[3 / 4], [1 / 4]]), rtol=1e-6
    )


def test_offset_does_not_depend_on_other_cells():
    layer = ComputeBernoulliOffset("m")
    alone = layer({"m": tf.constant(X[:1])})["m_offset"].numpy()
    together = layer({"m": tf.constant(X)})["m_offset"].numpy()[:1]
    np.testing.assert_allclose(alone, together)


def test_sparse_input_and_counts():
    counts = tf.sparse.from_dense(tf.constant(X * 5.0))
    out = ComputeBernoulliOffset("m")({"m": counts})
    np.testing.assert_allclose(
        out["m_offset"].numpy(), np.log([[3 / 4], [1 / 4]]), rtol=1e-6
    )


@pytest.mark.parametrize(
    "key, expected",
    [("m_matrix", "m_matrix_offset"), (("m", "matrix"), ("m", "offset"))],
)
def test_offset_key(key, expected):
    assert ComputeBernoulliOffset.offset_key(key) == expected
