"""Components whose encoder and decoders use different modalities
(encoder_modalities / decoder_modalities).

The fake preprocessor (see conftest.py) emits a library size for rna,
and the fake rna decoder scales by it. A decoder-only rna therefore
needs its matrix as an input, used only for the library size, which is
computed by the modifier from setup_libsize_modifier (patched here with
the same row sum the fake preprocessor computes).
"""

import numpy as np
import pytest
import tensorflow as tf

import cavachon.modules.components.component as component_module
from cavachon.environment.constants import Constants

from .conftest import BATCH, N_LATENT, N_VARS, make_batch, make_component


class FakeLibsizeModifier(tf.keras.layers.Layer):
    """Row sum of the matrix, like the fake preprocessor."""

    def __init__(self, modality_name, **kwargs):
        super().__init__(name=f"{modality_name}_libsize_modifier")
        self.key = f"{modality_name}_{Constants.TENSOR_NAME_X}"

    def call(self, inputs):
        x = inputs[self.key]
        return {
            self.key: x,
            f"{self.key}_{Constants.TENSOR_NAME_LIBSIZE}": tf.reduce_sum(
                x, axis=-1, keepdims=True
            ),
        }


@pytest.fixture
def libsize_modifier(fakes, monkeypatch):
    calls = []

    def setup(cls, modality_name, distribution_name, **kwargs):
        calls.append((modality_name, distribution_name))
        return FakeLibsizeModifier(modality_name)

    monkeypatch.setattr(
        component_module.Component, "setup_libsize_modifier", classmethod(setup)
    )
    return calls


def test_defaults_use_every_modality_for_both(fakes):
    c = make_component()
    assert c.encoder_modalities == ["rna", "atac"]
    assert c.decoder_modalities == ["rna", "atac"]
    assert c.matrix_modalities == ["rna", "atac"]


def test_encoder_only_reads_its_modalities(libsize_modifier):
    c = make_component(encoder_modalities=["atac"])
    assert c.preprocessor.modality_names == ["atac"]
    batch = make_batch()
    out = c.encode({"atac_matrix": batch["atac_matrix"]})
    expected = batch["atac_matrix"].numpy() @ c.encoder.w.numpy()
    np.testing.assert_allclose(out["z_parameters"].numpy(), expected, rtol=1e-5)


def test_decoder_only_modality_without_libsize_needs_no_matrix(fakes):
    # atac's decoder does not scale by the library size
    c = make_component(encoder_modalities=["rna"], decoder_modalities=["rna", "atac"])
    assert set(c.input) == {"rna_matrix", "rna_batch_effect", "atac_batch_effect"}
    assert c.matrix_modalities == ["rna"]
    out = c(c.select_inputs(make_batch()))
    assert out["atac_x_parameters"].shape == (BATCH, N_VARS["atac"])
    assert out["rna_x_parameters"].shape == (BATCH, N_VARS["rna"])


def test_encoder_only_modality_has_no_decoder_or_batch_effect_input(fakes):
    c = make_component(decoder_modalities=["atac"])
    assert set(c.decoders) == {"atac"}
    assert set(c.input) == {"rna_matrix", "atac_matrix", "atac_batch_effect"}
    out = c(c.select_inputs(make_batch()))
    assert "rna_x_parameters" not in out and "atac_x_parameters" in out


def test_decoder_only_modality_with_libsize_gets_it_from_its_matrix(
    libsize_modifier,
):
    c = make_component(encoder_modalities=["atac"], decoder_modalities=["rna", "atac"])
    assert libsize_modifier == [("rna", "dist_rna")]
    # the matrix is an input only for the library size
    assert set(c.input) == {
        "rna_matrix",
        "atac_matrix",
        "rna_batch_effect",
        "atac_batch_effect",
    }
    assert c.matrix_modalities == ["rna", "atac"]
    assert c.preprocessor.modality_names == ["atac"]

    batch = make_batch()
    out = c(c.select_inputs(batch))
    libsize = batch["rna_matrix"].numpy().sum(-1, keepdims=True)
    # the same decoding with the library size given explicitly
    given = c.decode(
        batch, out["z_hat"], libsize={"rna": tf.constant(libsize, tf.float32)}
    )
    np.testing.assert_allclose(
        out["rna_x_parameters"].numpy(), given["rna_x_parameters"].numpy(), rtol=1e-5
    )
    np.testing.assert_allclose(c.compute_libsize(batch)["rna"].numpy(), libsize)


def test_libsize_of_decoder_only_modality_matches_the_encoded_case(
    libsize_modifier,
):
    batch = make_batch()
    encoded = make_component(name="a").compute_libsize(batch)["rna"]
    decoder_only = make_component(
        name="b", encoder_modalities=["atac"], decoder_modalities=["rna"]
    ).compute_libsize({"rna_matrix": batch["rna_matrix"]})["rna"]
    np.testing.assert_allclose(decoder_only.numpy(), encoded.numpy())


def test_compute_libsize_of_decoder_only_modality_needs_its_matrix(
    libsize_modifier,
):
    c = make_component(encoder_modalities=["atac"], decoder_modalities=["rna"])
    with pytest.raises(ValueError, match="rna_matrix"):
        c.compute_libsize({"atac_matrix": make_batch()["atac_matrix"]})


def test_decode_checks_only_decoder_batch_effects(fakes):
    c = make_component(decoder_modalities=["atac"])
    batch = {"atac_batch_effect": make_batch()["atac_batch_effect"]}
    out = c.decode(batch, tf.ones((BATCH, N_LATENT)))
    assert set(out) == {"atac_x_parameters"}


def test_data_losses_only_for_decoder_modalities(fakes):
    c = make_component(encoder_modalities=["rna"], decoder_modalities=["atac"])
    c.compile(optimizer=tf.keras.optimizers.SGD(0.0))
    data_losses = [k for k in c.loss if k.endswith(Constants.MODEL_LOSS_DATA_POSTFIX)]
    assert data_losses == [f"atac_{Constants.MODEL_LOSS_DATA_POSTFIX}"]
    assert set(c._data_loss_weights["comp"]) == {"atac"}
    metrics = c.train_step(make_batch())
    assert f"atac_{Constants.MODEL_LOSS_DATA_POSTFIX}" in metrics
    assert f"rna_{Constants.MODEL_LOSS_DATA_POSTFIX}" not in metrics
