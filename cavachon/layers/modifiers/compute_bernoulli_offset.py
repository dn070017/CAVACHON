from typing import Hashable, Iterable, MutableMapping, Tuple, cast

import tensorflow as tf

from cavachon.environment.constants import Constants
from cavachon.utils.tensor_utils import TensorUtils


class ComputeBernoulliOffset(tf.keras.layers.Layer):
    """ComputeBernoulliOffset

    Modifier that stores the sequencing-depth offset of a binarized
    modality, without changing the data. The offset of a cell is the
    log of the fraction of its features that are non-zero:

        offset = log(max(n_nonzero, 1) / n_vars)

    The fraction uses a fixed denominator (the number of features), so
    it does not depend on the other cells in the batch. It is used by
    IndependentBernoulliParameterizer as the log depth of the
    complementary log-log link, see its modify_outputs.

    Attributes
    ----------
    key: Hashable
        key to access the (binarized) data.

    """

    def __init__(self, key: Hashable, *args, **kwargs):
        """Constructor for ComputeBernoulliOffset

        Parameters
        ----------
        key: Hashable
            key to access the (binarized) data.

        """
        super().__init__(*args, **kwargs)
        self.key = key

    @staticmethod
    def offset_key(key: Hashable) -> Hashable:
        """The key the offset is stored at: ``{key}_offset`` for str
        keys, the last element replaced by 'offset' for tuple keys."""
        if isinstance(key, str):
            return f"{key}_{Constants.TENSOR_NAME_OFFSET}"
        if isinstance(key, Iterable):
            return cast(Tuple[Hashable, ...], key)[:-1] + (
                Constants.TENSOR_NAME_OFFSET,
            )
        raise NotImplementedError(
            f"Expected key to be str or a hashable Iterable, get {type(key)}"
        )

    @staticmethod
    def compute_offset(tensor: tf.Tensor) -> tf.Tensor:
        """log fraction of non-zero features per row, with shape
        (batch, 1). Rows without any non-zero value count as one, so
        the offset stays finite."""
        tensor = tf.cast(tensor, tf.float32)
        n_nonzero = tf.reduce_sum(
            tf.cast(tf.not_equal(tensor, 0.0), tf.float32), axis=-1, keepdims=True
        )
        n_vars = tf.cast(tf.shape(tensor)[-1], tf.float32)
        return tf.math.log(tf.maximum(n_nonzero, 1.0) / n_vars)

    def call(
        self, inputs: MutableMapping[Hashable, tf.Tensor]
    ) -> MutableMapping[Hashable, tf.Tensor]:
        """Store the offset of the tf.Tensor at self.key.

        Parameters
        ----------
        inputs: MutableMapping[Hashable, tf.Tensor])
            inputs MutableMapping of tf.Tensor contains self.key

        Returns
        -------
        MutableMapping[Hashable, tf.Tensor]
            the inputs, with the unchanged data at self.key and the
            offset at offset_key(self.key).

        """
        tensor = inputs[self.key]
        if TensorUtils.is_sparse_tensor(tensor):
            tensor = tf.sparse.to_dense(tensor)
        inputs[self.offset_key(self.key)] = self.compute_offset(tensor)
        return inputs
