from typing import Dict, Mapping, Optional, Sequence

import tensorflow as tf

from cavachon.environment.constants import Constants
from cavachon.modules.parameterizers.parameterizer import Parameterizer
from cavachon.utils.reflection_handler import ReflectionHandler


class IndependentBernoulliParameterizer(Parameterizer):
    """IndependentBernoulliParameterizer

    Parameterizer for IndependentBernoulli. By defaults, the call()
    function expects a Mapping of tf.Tensor with 'input' and 'offset'.
    The call() function generate one single tf.Tensor which can be
    considered as the logits for IndependentBernoulli distribution.

    The sequencing depth is accounted for with a complementary log-log
    link. A binarized feature is read as "at least one read" from
    Poisson(depth * rate):

        p = 1 - exp(-exp(eta + offset))

    where eta is the log rate given by the decoder and offset is the
    log depth of the cell (see layers.modifiers.ComputeBernoulliOffset).
    The latent then only has to explain the rate, not the depth. The
    offset adds no weights.

    Attributes
    ----------
    default_libsize_scaling: bool
        class attributes, whether to scale by libsize by default (this
        is used when building tf.keras.Model to understand if the
        module requires multiple inputs.)

    default_offset: bool
        class attributes, whether to use the depth offset by default.

    libsize_scaling: bool
        whether to perform scaling by libsize.

    exp_transform: bool
        whether to perform exponential transformation. This will be
        performed after scaling by libsize by default.

    offset: bool
        whether to use the depth offset (complementary log-log link).

    See Also
    --------
    distributions.IndependentBernoulliDistribution
        the compatible distribution.

    layers.parameterizer.IndependentBernoulli
        the parameterizer layer.

    layers.modifiers.ComputeBernoulliOffset
        computes the offset in the preprocessor.

    modules.parameterizer.Parameterizer
        the parent class.

    """

    default_libsize_scaling = False
    default_offset = True
    # bounds of eta + offset: keeps exp() finite in float32, far outside
    # the range of real probabilities
    MIN_LOG_RATE = -40.0
    MAX_LOG_RATE = 20.0

    def __init__(self, *args, offset: bool = False, **kwargs):
        """Constructor for IndependentBernoulli. Should not be called
        directly most of the time. Please use make() to create the
        model.

        Parameters
        ----------
        args: Any
            parameters used to initialize IndependentBernoulli.

        offset: bool, optional
            whether the model uses the depth offset. Defaults to False
            (make() passes default_offset).

        kwargs: Mapping[str, Any]
            parameters used to initialize IndependentBernoulli.

        """
        super().__init__(*args, **kwargs)
        self.offset = offset

    @property
    def size_input_name(self) -> Optional[str]:
        """'offset' when the depth offset is used (see Parameterizer)."""
        if self.offset:
            return Constants.TENSOR_NAME_OFFSET
        return super().size_input_name

    @classmethod
    def cloglog_logits(cls, inputs: Sequence[tf.Tensor]) -> tf.Tensor:
        """Logits of p = 1 - exp(-exp(eta + offset)).

        Parameters
        ----------
        inputs: Sequence[tf.Tensor]
            eta, with shape (batch, event_dims), and offset, with shape
            (batch, 1).

        Returns
        -------
        tf.Tensor
            logits, log(p / (1 - p)) = rate + log(1 - exp(-rate)).

        """
        eta, offset = inputs
        log_rate = tf.clip_by_value(eta + offset, cls.MIN_LOG_RATE, cls.MAX_LOG_RATE)
        rate = tf.math.exp(log_rate)
        return rate + cls.log1mexp(rate)

    @staticmethod
    def log1mexp(x: tf.Tensor) -> tf.Tensor:
        """log(1 - exp(-x)) for x > 0, with a finite gradient.

        Same values as tfp.math.log1mexp (log(-expm1(-x)) below log(2),
        log1p(-exp(-x)) above), but each branch only sees the inputs it
        is used for. tfp's tf.where feeds every x to both branches: for
        x below about 1e-7, exp(-x) is 1 in float32, the unused
        log1p(-exp(-x)) has an infinite gradient, and tf.where turns it
        into NaN (0 * inf), so the gradient wrt eta was NaN wherever
        eta + offset < about -16.

        Parameters
        ----------
        x: tf.Tensor
            positive inputs.

        Returns
        -------
        tf.Tensor
            log(1 - exp(-x)).

        """
        log_2 = tf.math.log(tf.constant(2.0, dtype=x.dtype))
        small = x < log_2
        # the unused branch gets log(2), where both are finite
        x_small = tf.where(small, x, log_2)
        x_large = tf.where(small, log_2, x)
        return tf.where(
            small,
            tf.math.log(-tf.math.expm1(-x_small)),
            tf.math.log1p(-tf.math.exp(-x_large)),
        )

    def compute_attribution_target(self, inputs: Mapping[str, tf.Tensor]):
        outputs = self.layer(inputs.get(Constants.TENSOR_NAME_X))
        if self.offset:
            outputs = self.cloglog_logits(
                [outputs, inputs.get(Constants.TENSOR_NAME_OFFSET)]
            )

        return tf.keras.activations.sigmoid(outputs)

    @classmethod
    def setup_inputs(  # type: ignore[override]  # adds offset
        cls,
        input_dims: int,
        libsize_scaling: bool = False,
        offset: bool = False,
        **kwargs,
    ) -> Mapping[str, tf.keras.Input]:
        """Inputs of the parent class, plus 'offset' (shape (batch, 1))
        when the depth offset is used."""
        inputs: Dict[str, tf.Tensor] = dict(
            super().setup_inputs(input_dims, libsize_scaling, **kwargs)
        )
        if offset:
            inputs.setdefault(Constants.TENSOR_NAME_OFFSET, tf.keras.Input(shape=(1,)))
        return inputs

    @classmethod
    def modify_outputs(  # type: ignore[override]  # adds offset
        cls,
        inputs: Mapping[str, tf.keras.Input],
        outputs: tf.Tensor,
        libsize_scaling: bool = False,
        exp_transform: bool = False,
        offset: bool = False,
        **kwargs,
    ) -> tf.Tensor:
        """Outputs of the parent class, then the complementary log-log
        link with the depth offset when it is used (see
        cloglog_logits)."""
        outputs = super().modify_outputs(
            inputs=inputs,
            outputs=outputs,
            libsize_scaling=libsize_scaling,
            exp_transform=exp_transform,
        )
        if offset:
            # Lambda so it also applies to KerasTensors (Keras 3).
            outputs = tf.keras.layers.Lambda(cls.cloglog_logits)(
                [outputs, inputs.get(Constants.TENSOR_NAME_OFFSET)]
            )
        return outputs

    @classmethod
    def make(  # type: ignore[override]  # does not accept extra **kwargs
        cls,
        input_dims: int,
        event_dims: int,
        name: str = "independent_bernoulli",
        libsize_scaling: bool = False,
        exp_transform: bool = False,
        offset: Optional[bool] = None,
    ):
        """Make the tf.keras.Model using the functional API of
        Tensorflow.

        Parameters
        ----------
        input_dims: int
            input tf.Tensor dimension. By default, it should be the
            last dimension of the outputs from previous layer.

        event_dims: int
            number of event dimensions for the outputs distribution.

        name: str, optional
            Name for the tensorflow model. Defaults to
            'independent_bernoulli'.

        libsize_scaling: bool, optional
            whether to perform scaling by libsize. Defaults to False.

        exp_transform: bool, optional
            whether to perform exponential transformation. This will be
            performed after scaling by libsize by default. Defaults to
            False.

        offset: bool, optional
            whether to use the depth offset (complementary log-log
            link). Defaults to None: default_offset (True).

        Returns
        -------
        tf.keras.Model
            Created model using Tensorflow functional API.

        """
        if offset is None:
            offset = cls.default_offset
        inputs = cls.setup_inputs(input_dims, libsize_scaling, offset=offset)
        layer_class = ReflectionHandler.get_class_by_name(
            f"{cls.__name__}", "layers/parameterizers", "Layer"
        )
        layer = layer_class(event_dims=event_dims, name=name)
        outputs = layer(inputs.get(Constants.TENSOR_NAME_X))
        outputs = cls.modify_outputs(
            inputs=inputs,
            outputs=outputs,
            libsize_scaling=libsize_scaling,
            exp_transform=exp_transform,
            offset=offset,
        )

        return cls(
            inputs=inputs,
            outputs=outputs,
            name=name,
            layer=layer,
            libsize_scaling=libsize_scaling,
            exp_transform=exp_transform,
            offset=offset,
        )
