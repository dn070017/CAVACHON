from typing import Dict, Optional

import tensorflow as tf

from cavachon.environment.constants import Constants
from cavachon.utils.reflection_handler import ReflectionHandler
from cavachon.utils.tensor_utils import TensorUtils


class DecoderDataParameterizer(tf.keras.Model):
    """DecoderDataParameterizer

    Decoder and parameterizer for data distributions. This base module
    is implemented with Tensorflow sequential API.

    Attributes
    ----------
    backbone_network: tf.keras.Model
        backbone network for decoder.

    x_parameterizer: tf.keras.Model
        parameterizer for data distribution.

    """

    def __init__(
        self,
        distribution_name: str,
        n_vars: int = 5,
        n_layers: int = 3,
        *args,
        **kwargs,
    ):
        """Constructor DecoderDataParameterizer

        Parameters
        ----------
        distribution_name: str
            distribution name for the modality to be decoded. By
            default, this is used to automatically find the
            parameterizer in modules.parameterizers

        n_vars: int, optional:
            number of event dimension for data distributions. Defaults
            to 5.

        n_layers: int, optional
            number of layers constructed in the backbone network.
            Defaults to 3.

        """
        super().__init__(*args, **kwargs)

        distribution_parameterizer = ReflectionHandler.get_class_by_name(
            distribution_name, "modules/parameterizers", "Parameterizer"
        )

        self.backbone_network = TensorUtils.create_backbone_layers(
            n_layers=n_layers,
            base_n_neurons=32,
            activation="swish",
            name=f"{self.name}_{Constants.MODULE_BACKBONE}",
        )

        input_dims = 0
        for layer in self.backbone_network.layers[::-1]:
            if isinstance(layer, tf.keras.layers.Dense):
                input_dims = layer.units
                break

        self.x_parameterizer = distribution_parameterizer.make(
            input_dims=input_dims,
            event_dims=n_vars,
            name=f"{self.name}_{Constants.MODULE_X_PARAMETERIZER}",
        )

    @property
    def size_input_name(self) -> Optional[str]:
        """Per-cell input of the parameterizer besides 'matrix'
        ('libsize', 'offset' or None, see
        Parameterizer.size_input_name). Parameterizers without the
        property take 'libsize' when they scale by it."""
        name = getattr(self.x_parameterizer, "size_input_name", None)
        if name is None and getattr(self.x_parameterizer, "libsize_scaling", False):
            name = Constants.TENSOR_NAME_LIBSIZE
        return name

    def compute_attribution_target(self, inputs: tf.Tensor):
        result = self.backbone_network(
            inputs.get(Constants.TENSOR_NAME_X), training=False
        )
        x_parameterizer_inputs: Dict[str, tf.Tensor] = dict()
        x_parameterizer_inputs.setdefault(Constants.TENSOR_NAME_X, result)
        size_input_name = self.size_input_name
        if size_input_name is not None:
            x_parameterizer_inputs.setdefault(
                size_input_name, inputs.get(size_input_name)
            )

        return self.x_parameterizer.compute_attribution_target(x_parameterizer_inputs)

    def call(
        self,
        inputs: tf.Tensor,
        training: bool = False,
        mask: Optional[tf.Tensor] = None,
    ) -> tf.Tensor:
        """Forward pass for DecoderDataParameterizer.

        Parameters
        ----------
        inputs: Mapping[str, tf.Tensor]
            inputs Tensors for the decoder, where keys are 'matrix' and
            the per-cell input of the parameterizer, if it takes one
            ('libsize' or 'offset', see Parameterizer.size_input_name). (by defaults, expect the outputs
            by HierarchicalEncoder)

        training: bool, optional
            whether to run the network in training mode. Defaults to
            False.

        mask: tf.Tensor, optional
            a mask or list of masks. Defaults to None.

        Returns
        -------
        tf.Tensor
            parameters for the data distributions.

        """
        result = self.backbone_network(
            inputs.get(Constants.TENSOR_NAME_X), training=training, mask=mask
        )
        x_parameterizer_inputs: Dict[str, tf.Tensor] = dict()
        x_parameterizer_inputs.setdefault(Constants.TENSOR_NAME_X, result)
        size_input_name = self.size_input_name
        if size_input_name is not None:
            x_parameterizer_inputs.setdefault(
                size_input_name, inputs.get(size_input_name)
            )
        result = self.x_parameterizer(
            x_parameterizer_inputs, training=training, mask=mask
        )

        return result

    def train_step(self, data):
        raise NotImplementedError()
