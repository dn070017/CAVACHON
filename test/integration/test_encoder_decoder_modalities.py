"""End-to-end check of encoder_modalities / decoder_modalities with the
real Model and Component (no fakes): a ZINB RNA (decoder scales by the
library size) and a Bernoulli ATAC (decoder takes the depth offset)."""

import numpy as np
import pytest
import tensorflow as tf

from cavachon.config import ComponentConfig
from cavachon.model.model import Model

N, N_RNA, N_ATAC = 8, 7, 9
DISTRIBUTIONS = {
    "RNA": "IndependentZeroInflatedNegativeBinomial",
    "ATAC": "IndependentBernoulli",
}


def make_config(name, encoder=None, decoder=None, **kwargs):
    config = ComponentConfig(
        name=name,
        modalities=[{"name": "RNA"}, {"name": "ATAC"}],
        encoder_modalities=encoder,
        decoder_modalities=decoder,
        n_latent_dims=2,
        n_encoder_layers=1,
        **kwargs,
    )
    config.distribution_names = dict(DISTRIBUTIONS)
    config.n_vars = {"RNA": N_RNA, "ATAC": N_ATAC}
    config.n_vars_batch_effect = {"RNA": 1, "ATAC": 1}
    return config


@pytest.fixture(scope="module")
def model():
    return Model.make(
        [
            make_config("RNA_All", ["RNA"], ["RNA", "ATAC"]),
            make_config("ATAC_All", ["ATAC"], ["RNA", "ATAC"]),
            make_config(
                "ATAC_Only", ["ATAC"], ["ATAC"], conditioned_on_z_hat=["RNA_All"]
            ),
        ]
    )


@pytest.fixture
def batch():
    rng = np.random.default_rng(0)
    return {
        "RNA_matrix": tf.constant(rng.poisson(3, (N, N_RNA)), tf.float32),
        "ATAC_matrix": tf.constant(rng.binomial(1, 0.3, (N, N_ATAC)), tf.float32),
        "RNA_batch_effect": tf.zeros((N, 1)),
        "ATAC_batch_effect": tf.zeros((N, 1)),
    }


def test_component_inputs(model):
    inputs = {name: set(c.input) for name, c in model.components.items()}
    # ATAC (Bernoulli) is decoded by RNA_All: its matrix gives the offset
    assert inputs["RNA_All"] == {
        "RNA_matrix",
        "ATAC_matrix",
        "RNA_batch_effect",
        "ATAC_batch_effect",
    }
    # RNA (ZINB) is decoded by ATAC_All: its matrix gives the library size
    assert inputs["ATAC_All"] == {
        "RNA_matrix",
        "ATAC_matrix",
        "RNA_batch_effect",
        "ATAC_batch_effect",
    }
    assert set(model.components["ATAC_All"].decoders) == {"RNA", "ATAC"}
    assert set(model.components["ATAC_Only"].decoders) == {"ATAC"}


def test_decoder_only_libsize_is_the_encoded_one(model, batch):
    encoded = model.components["RNA_All"].compute_libsize(batch)["RNA"]
    decoder_only = model.components["ATAC_All"].compute_libsize(batch)["RNA"]
    np.testing.assert_allclose(decoder_only.numpy(), encoded.numpy())

    # and the forward pass uses that library size
    outputs = model(model.select_inputs(batch))
    given = model.components["ATAC_All"].decode(
        batch, outputs["ATAC_All_z_hat"], libsize={"RNA": encoded}
    )
    np.testing.assert_allclose(
        given["RNA_x_parameters"].numpy(),
        outputs["ATAC_All_RNA_x_parameters"].numpy(),
        rtol=1e-5,
    )


def test_decoder_only_offset_is_the_encoded_one(model, batch):
    encoded = model.components["ATAC_All"].compute_libsize(batch)["ATAC"]
    decoder_only = model.components["RNA_All"].compute_libsize(batch)["ATAC"]
    np.testing.assert_allclose(decoder_only.numpy(), encoded.numpy())
    # log of the fraction of open features
    expected = np.log(
        np.maximum((batch["ATAC_matrix"].numpy() > 0).sum(1, keepdims=True), 1) / N_ATAC
    )
    np.testing.assert_allclose(encoded.numpy(), expected, rtol=1e-6)

    outputs = model(model.select_inputs(batch))
    given = model.components["RNA_All"].decode(
        batch, outputs["RNA_All_z_hat"], libsize={"ATAC": encoded}
    )
    np.testing.assert_allclose(
        given["ATAC_x_parameters"].numpy(),
        outputs["RNA_All_ATAC_x_parameters"].numpy(),
        rtol=1e-5,
    )


def test_outputs_and_losses_follow_decoder_modalities(model, batch):
    outputs = model(model.select_inputs(batch))
    x_keys = {k for k in outputs if k.endswith("x_parameters")}
    assert x_keys == {
        "RNA_All_RNA_x_parameters",
        "RNA_All_ATAC_x_parameters",
        "ATAC_All_RNA_x_parameters",
        "ATAC_All_ATAC_x_parameters",
        "ATAC_Only_ATAC_x_parameters",
    }
    model.compile(optimizer=tf.keras.optimizers.SGD(0.0))
    data_losses = {k for k in model.loss if "negative_log_data_likelihood" in k}
    assert data_losses == {
        f"{k[: -len('x_parameters')]}negative_log_data_likelihood" for k in x_keys
    }
    metrics = model.train_step(batch)
    assert np.isfinite(float(metrics["loss"]))


def test_encode_needs_only_the_encoder_matrices(model, batch):
    out = model.encode({"ATAC_matrix": batch["ATAC_matrix"]}, components=["ATAC_All"])
    assert out["z"]["ATAC_All"].shape == (N, 2)
