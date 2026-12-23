"""Unit tests for the concrete parameterizers in
cavachon.modules.parameterizers (Bernoulli, ZINB, MVN-diag, mixture MVN-diag,
StudentT).

Mocked: ReflectionHandler.get_class_by_name -> FakeParameterizerLayer
(identity), so that input_dims == n_params * event_dims and the output
of the module equals the post-processed input.
"""

import numpy as np
import pytest
import tensorflow as tf

from cavachon.environment.constants import Constants
from cavachon.modules.parameterizers import (
    IndependentBernoulliParameterizer,
    IndependentZeroInflatedNegativeBinomialParameterizer,
    MixtureMultivariateNormalDiagParameterizer,
    MultivariateNormalDiagParameterizer,
    Parameterizer,
    StudenttParameterizer,
)
from test.modules.parameterizers.conftest import FakeParameterizerLayer

X = Constants.TENSOR_NAME_X
L = Constants.TENSOR_NAME_LIBSIZE
OFF = Constants.TENSOR_NAME_OFFSET
ZINB = IndependentZeroInflatedNegativeBinomialParameterizer


@pytest.mark.parametrize(
    "cls, default_name, default_libsize",
    [
        (IndependentBernoulliParameterizer, "independent_bernoulli", False),
        (ZINB, "independent_zero_inflated_negative_binomial", True),
        (MultivariateNormalDiagParameterizer, "multivariate_normal_diag", False),
        (StudenttParameterizer, "student_t", False),
    ],
)
def test_reflection_name_defaults_and_class(
    fake_layer, cls, default_name, default_libsize
):
    model = cls.make(input_dims=6, event_dims=2)
    fake_layer.assert_called_once_with(cls.__name__, "layers/parameterizers", "Layer")
    assert isinstance(model, cls) and isinstance(model, Parameterizer)
    assert model.name == default_name
    assert FakeParameterizerLayer.instances[0].name == default_name
    assert FakeParameterizerLayer.instances[0].event_dims == 2
    assert cls.default_libsize_scaling is default_libsize
    assert model.libsize_scaling is default_libsize


class TestBernoulli:
    X = np.array([[-2.0, 0.0, 3.0], [1.0, -30.0, 0.5]], dtype=np.float32)
    OFFSET = np.array([[np.log(0.05)], [0.0]], dtype=np.float32)

    @staticmethod
    def cloglog(eta, offset):
        """logit of p = 1 - exp(-exp(eta + offset)), in float64."""
        p = -np.expm1(-np.exp(eta.astype(np.float64) + offset))
        return np.log(p) - np.log1p(-p)

    def test_defaults_require_offset_input(self, fake_layer):
        model = IndependentBernoulliParameterizer.make(input_dims=3, event_dims=3)
        assert set(model.input) == {X, OFF}
        assert model.offset is True
        assert IndependentBernoulliParameterizer.default_offset is True
        assert model.size_input_name == OFF
        assert model.exp_transform is False

    def test_offset_gives_cloglog_logits(self, fake_layer):
        model = IndependentBernoulliParameterizer.make(input_dims=3, event_dims=3)
        out = model({X: tf.constant(self.X), OFF: tf.constant(self.OFFSET)})
        np.testing.assert_allclose(
            out.numpy(), self.cloglog(self.X, self.OFFSET), rtol=1e-4, atol=1e-5
        )

    def test_deeper_cells_get_higher_probabilities(self, fake_layer):
        model = IndependentBernoulliParameterizer.make(input_dims=3, event_dims=3)
        eta = tf.constant(np.repeat(self.X[:1], 2, 0))
        out = model({X: eta, OFF: tf.constant([[np.log(0.01)], [np.log(0.1)]])})
        assert np.all(out.numpy()[1] > out.numpy()[0])

    def test_offset_gradient_is_finite(self):
        eta = tf.constant(np.array([[-60.0, -5.0, 0.0, 5.0, 60.0]], dtype=np.float32))
        with tf.GradientTape() as tape:
            tape.watch(eta)
            out = IndependentBernoulliParameterizer.cloglog_logits(
                [eta, tf.constant([[0.0]])]
            )
            total = tf.reduce_sum(out)
        grad = tape.gradient(total, eta).numpy()
        assert np.all(np.isfinite(out.numpy())) and np.all(np.isfinite(grad))
        # inside the bounds the logits grow with eta
        assert np.all(grad[0, 1:4] > 0)

    def test_gradient_is_finite_for_tiny_rates(self):
        # inside the clip bounds but with exp(-rate) == 1 in float32
        eta = tf.constant([[-39.0, -30.0, -20.0, -17.0, -16.0]])
        with tf.GradientTape() as tape:
            tape.watch(eta)
            out = IndependentBernoulliParameterizer.cloglog_logits(
                [eta, tf.constant([[0.0]])]
            )
        grad = tape.gradient(out, eta).numpy()
        # logits ~ log(rate) = eta for tiny rates, so d logits / d eta ~ 1
        np.testing.assert_allclose(out.numpy(), eta.numpy(), rtol=1e-5)
        np.testing.assert_allclose(grad, 1.0, rtol=1e-5)

    def test_log1mexp_matches_the_closed_form(self):
        x = np.array([1e-6, 1e-3, 0.5, np.log(2.0), 1.0, 5.0, 20.0])
        out = IndependentBernoulliParameterizer.log1mexp(tf.constant(x, tf.float32))
        np.testing.assert_allclose(
            out.numpy(), np.log(-np.expm1(-x)), rtol=1e-5, atol=1e-6
        )

    def test_without_offset_logits_pass_through(self, fake_layer):
        model = IndependentBernoulliParameterizer.make(
            input_dims=3, event_dims=3, name="b", offset=False
        )
        out = model({X: tf.constant(self.X)})
        np.testing.assert_allclose(out.numpy(), self.X)
        assert set(model.input) == {X}
        assert model.size_input_name is None

    def test_attribution_target_is_sigmoid_of_cloglog(self, fake_layer):
        model = IndependentBernoulliParameterizer.make(input_dims=3, event_dims=3)
        att = model.compute_attribution_target(
            {X: tf.constant(self.X), OFF: tf.constant(self.OFFSET)}
        )
        expected = 1 / (1 + np.exp(-self.cloglog(self.X, self.OFFSET)))
        np.testing.assert_allclose(att.numpy(), expected, rtol=1e-4, atol=1e-6)

    def test_attribution_target_without_offset_is_sigmoid(self, fake_layer):
        model = IndependentBernoulliParameterizer.make(
            input_dims=3, event_dims=3, offset=False
        )
        att = model.compute_attribution_target({X: tf.constant(self.X)})
        np.testing.assert_allclose(att.numpy(), 1 / (1 + np.exp(-self.X)), rtol=1e-6)


def _zinb_in(logits, mean, disp):
    return tf.constant(np.concatenate([logits, mean, disp], axis=-1).astype(np.float32))


class TestZINB:
    LOGITS = np.array([[0.1, -0.2], [0.3, 0.4]], dtype=np.float32)
    DISP = np.array([[1.5, 2.5], [3.5, 4.5]], dtype=np.float32)

    def test_defaults_require_libsize_input(self, fake_layer):
        model = ZINB.make(input_dims=6, event_dims=2)
        assert set(model.input) == {X, L}
        assert model.exp_transform is True

    def test_order_logits_mean_dispersion_and_transform(self, fake_layer):
        model = ZINB.make(input_dims=6, event_dims=2)
        mean = np.array([[0.5, 10.0], [0.0, -1.0]], dtype=np.float32)
        libsize = np.array([[2.0], [3.0]], dtype=np.float32)
        out = model(
            {X: _zinb_in(self.LOGITS, mean, self.DISP), L: tf.constant(libsize)}
        ).numpy()
        assert out.shape == (2, 6)
        logits, m, disp = np.split(out, 3, axis=-1)
        np.testing.assert_allclose(logits, self.LOGITS)
        np.testing.assert_allclose(disp, self.DISP)
        # libsize scaling first, then soft cap at 15, exp(.)-1, floor at 1e-7
        scaled = 15.0 - np.logaddexp(0.0, 15.0 - mean * libsize)
        expected = np.exp(scaled) - 1
        expected = np.where(expected <= 0, 1e-7, expected)
        np.testing.assert_allclose(m, expected, rtol=1e-5)
        assert np.all(m > 0)
        # log mean 20 (10 x libsize 2) stays below the cap of 15
        assert np.log1p(m[0, 1]) < 15.0
        np.testing.assert_allclose(np.log1p(m[0, 1]), 15.0, atol=1e-2)
        assert m[1, 0] == pytest.approx(1e-7) and m[1, 1] == pytest.approx(1e-7)

    def test_soft_cap_is_identity_below_and_bounded_above(self):
        x = tf.constant([-5.0, 0.0, 7.0, 10.0, 15.0, 30.0, 1000.0])
        capped = ZINB.soft_cap(x).numpy()
        # below the cap the shift is log(1 + exp(x - 15)) ~ exp(x - 15)
        np.testing.assert_allclose(
            capped, 15.0 - np.logaddexp(0.0, 15.0 - x.numpy()), rtol=1e-6
        )
        np.testing.assert_allclose(capped[:3], [-5.0, 0.0, 7.0], atol=4e-4)
        assert np.all(capped < 15.0 + 1e-6) and np.all(np.diff(capped) > -1e-6)
        assert np.all(np.isfinite(np.exp(capped)))
        assert ZINB.MAX_LOG_MEAN == 15.0

    def test_soft_cap_gradient_never_vanishes_above_the_cap(self):
        # a hard clip at the cap has zero gradient there; sigmoid(cap - x)
        x = tf.constant([7.0, 15.0, 20.0])
        with tf.GradientTape() as tape:
            tape.watch(x)
            y = ZINB.soft_cap(x)
        grad = tape.gradient(y, x).numpy()
        np.testing.assert_allclose(grad, 1 / (1 + np.exp(x.numpy() - 15.0)), rtol=1e-5)
        assert np.all(grad > 0)

    def test_no_libsize_no_exp_only_floors_mean(self, fake_layer):
        model = ZINB.make(
            input_dims=6, event_dims=2, libsize_scaling=False, exp_transform=False
        )
        assert list(model.input) == [X]
        mean = np.array([[0.5, -3.0], [0.0, 8.0]], dtype=np.float32)
        out = model({X: _zinb_in(self.LOGITS, mean, self.DISP)}).numpy()
        _, m, _ = np.split(out, 3, axis=-1)
        np.testing.assert_allclose(m, np.where(mean <= 0, 1e-7, mean), rtol=1e-6)

    @pytest.mark.parametrize(
        "libsize_scaling, exp_transform", [(True, True), (True, False), (False, True)]
    )
    def test_attribution_target_equals_mean_slice(
        self, fake_layer, libsize_scaling, exp_transform
    ):
        model = ZINB.make(
            input_dims=6,
            event_dims=2,
            libsize_scaling=libsize_scaling,
            exp_transform=exp_transform,
        )
        mean = np.array([[0.5, 10.0], [0.0, -1.0]], dtype=np.float32)
        inputs = {X: _zinb_in(self.LOGITS, mean, self.DISP)}
        if libsize_scaling:
            inputs[L] = tf.constant([[2.0], [3.0]])
        full = model(inputs).numpy()
        att = model.compute_attribution_target(inputs).numpy()
        np.testing.assert_allclose(att, np.split(full, 3, axis=-1)[1], rtol=1e-5)


class TestMVN:
    def test_loc_scale_pass_through(self, fake_layer):
        model = MultivariateNormalDiagParameterizer.make(
            input_dims=4, event_dims=2, name="mvn"
        )
        x = np.array([[1.0, -2.0, 0.3, 0.7]], dtype=np.float32)
        out = model({X: tf.constant(x)})
        np.testing.assert_allclose(out.numpy(), x)
        assert model.exp_transform is False

    def test_exp_transform_option(self, fake_layer):
        model = MultivariateNormalDiagParameterizer.make(
            input_dims=2, event_dims=1, exp_transform=True
        )
        x = np.array([[0.0, 1.0]], dtype=np.float32)
        np.testing.assert_allclose(
            model({X: tf.constant(x)}).numpy(), np.exp(x), rtol=1e-6
        )


class TestMixtureMVN:
    def test_n_components_forwarded_to_layer(self, fake_layer):
        model = MixtureMultivariateNormalDiagParameterizer.make(
            input_dims=4, event_dims=2, n_components=3
        )
        fake_layer.assert_called_once_with(
            "MixtureMultivariateNormalDiagParameterizer",
            "layers/parameterizers",
            "Layer",
        )
        layer = FakeParameterizerLayer.instances[0]
        assert layer.extra_kwargs == {"n_components": 3}
        assert layer.name == "mixture_multivariate_normal_diag"
        assert model.libsize_scaling is False and model.exp_transform is False
        x = np.arange(8, dtype=np.float32).reshape(2, 4)
        np.testing.assert_allclose(model({X: tf.constant(x)}).numpy(), x)

    def test_n_components_required(self, fake_layer):
        with pytest.raises(TypeError):
            MixtureMultivariateNormalDiagParameterizer.make(input_dims=4, event_dims=2)


class TestStudentT:
    def test_pass_through(self, fake_layer):
        model = StudenttParameterizer.make(input_dims=6, event_dims=2, name="t")
        x = np.arange(6, dtype=np.float32).reshape(1, 6)
        np.testing.assert_allclose(model({X: tf.constant(x)}).numpy(), x)
        assert list(model.input) == [X]

    def test_scaling_options_are_forced_off(self, fake_layer):
        # current (documented-by-comment) behaviour: options are overridden
        model = StudenttParameterizer.make(
            input_dims=6, event_dims=2, libsize_scaling=True, exp_transform=True
        )
        assert model.libsize_scaling is False and model.exp_transform is False
        assert FakeParameterizerLayer.instances[0].extra_kwargs == {}
