from typing import Dict, List, Mapping, Optional, Sequence, Union

import muon as mu
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm

from cavachon.dataloader.dataloader import DataLoader
from cavachon.environment.constants import Constants
from cavachon.layers.parameterizers.multivariate_normal_diag_sampler import (
    MultivariateNormalDiagSampler,
)
from cavachon.model.model import Model
from cavachon.modules.components.component import Component


class AttributionAnalysis:
    """AttributionAnalysis

    Attribution analysis of the latent representation of the component
    to the outputs.

    Attributes
    ----------
    mdata: muon.MuData
        the MuData for analysis.

    model: tf.keras.Model
        the trained generative model.

    batch_effect_colnames: Dict[str, List[str]], optional the batch
        effect columns for each modality. Defaults to None.

    distribution_names: Dict[str, str], optional
        the distribution names for each modality. Defaults to None.

    """

    def __init__(
        self,
        mdata: mu.MuData,
        model: tf.keras.Model,
        batch_effect_colnames: Optional[Dict[str, List[str]]] = None,
        distribution_names: Optional[Dict[str, str]] = None,
        batch_effect_encoders: Optional[Dict[str, Dict[str, LabelEncoder]]] = None,
    ):
        """Constructor for ContributionAnalysis.

        Parameters
        ----------
        mdata: muon.MuData
            the MuData for analysis.

        model: tf.keras.Model
            the trained generative model.

        batch_effect_colnames: Dict[str, List[str]], optional
            the batch effect columns for each modality. Modalities not
            listed (or None) use adata.uns['cavachon'], as in
            DataLoader. Defaults to None.

        distribution_names: Dict[str, str], optional
            the distribution names for each modality. Modalities not
            listed (or None) use adata.uns['cavachon'], as in
            DataLoader. Defaults to None.

        batch_effect_encoders: Dict[str, Dict[str, LabelEncoder]], optional
            the fitted batch effect encoders of each modality. Defaults
            to None (fitted from the data).

        """
        self.mdata = mdata
        self.model = model
        self.dataloader = DataLoader(
            self.mdata,
            1,
            # DataLoader takes mappings (empty: everything from adata.uns)
            batch_effect_colnames or {},
            distribution_names or {},
            batch_effect_encoders,
        )

    def compute_integrated_gradient(
        self,
        component: str,
        modality: str,
        with_respect_to: str,
        steps: int = 10,
        selected_variables: Optional[Sequence[str]] = None,
        batch_size: int = 128,
        reduce_features: bool = False,
    ) -> np.ndarray:
        """Compute the integrated gradients of ∂rho_m/∂z_m.

        For every cell, z of ``with_respect_to`` moves along the straight
        path from 0 (the baseline) to its z, while the z of every other
        component stays at its own value. The gradient is taken at each
        point alpha * z of the path (left Riemann sum over ``steps``),
        so the attributions of a cell sum to f(z) - f(z with z of
        ``with_respect_to`` set to 0).

        Parameters
        ----------
        component: str
            the outputs of which component to used.

        modality: str
            which modality of the outputs of the component to used.

        with_respect_to: str
            compute integrated gradients with respect to the latent
            representation of which component.

        steps: int, optional
            steps in integrated gradients. Defaults to 10.

        selected_variables: Optional[Sequence[str]], optional
            the variables to used. The provided variables needs to
            match the indices of mdata[modality].var. All variables
            will be used if provided with None. Defaults to None.

        batch_size: int, optional
            batch size used for the forward pass. Defaults to 128

        reduce_features: bool, optional
            replace the features by the mean absolute attribution over
            them, per batch, so only (batch_size, n_latent_dims, 1) is
            kept per batch instead of (batch_size, n_latent_dims,
            n_features). The absolute value is taken after the
            integration over the steps. Defaults to False.

        Returns
        -------
        np.ndarray
            integrated gradients of ∂rho_m/∂z_m, with shape (n_cells,
            n_latent_dims, n_features), or (n_cells, n_latent_dims, 1)
            with ``reduce_features``.

        Raises
        ------
        ValueError
            if the outputs of ``component`` don't depend on the latent of
            ``with_respect_to``: it is not ``component`` or one of its
            ancestors (through ``conditioned_on_z`` /
            ``conditioned_on_z_hat``).

        """
        selected_indices: Sequence[int]
        if selected_variables is not None:
            selected_indices = [
                self.mdata[modality].var.index.get_loc(var)
                for var in selected_variables
            ]
        else:
            selected_indices = list(range(self.mdata[modality].var.shape[0]))

        progress_message = "Computing integrated gradient"
        # DataLoader.__init__ always builds the dataset.
        assert self.dataloader.dataset is not None
        integrated_gradients = []
        for batch in tqdm(
            self.dataloader.dataset.batch(batch_size),
            desc=progress_message,
        ):
            outputs = self.model(batch, training=False)
            z = outputs[f"{with_respect_to}_{Constants.MODEL_OUTPUTS_Z}"]
            unintegrated_gradients_batch = None
            # the point on the path is the input the derivatives are
            # taken at, so the gradient is f'(alpha * z), not
            # alpha * f'(alpha * z)
            n_cells, n_latent_dims = z.shape
            for alpha in tqdm([x / steps for x in range(steps)]):
                z_variable = tf.constant(alpha * z)
                # forward mode: one Jacobian-vector product per latent dim
                # gives d target / d z_k of every feature at once, so a
                # step costs n_latent_dims forward passes instead of one
                # backward pass per feature (the cells of a batch don't
                # affect each other, so one tangent covers all of them)
                gradients_tmp = []
                for latent_dim in range(n_latent_dims):
                    tangent = tf.one_hot(
                        tf.fill([n_cells], latent_dim),
                        n_latent_dims,
                        dtype=z_variable.dtype,
                    )
                    with tf.autodiff.ForwardAccumulator(
                        primals=z_variable, tangents=tangent
                    ) as accumulator:
                        attribution_target = self.compute_attribution_target_batch(
                            batch=batch,
                            component=component,
                            modality=modality,
                            with_respect_to=with_respect_to,
                            z_variable=z_variable,
                        )
                    gradients_k_dim = accumulator.jvp(attribution_target)
                    if gradients_k_dim is None:
                        # the target doesn't depend on this latent at all
                        raise ValueError(
                            f"'{with_respect_to}' (with_respect_to) is not "
                            f"upstream of '{component}': the outputs of "
                            f"'{component}' don't depend on its latent. Use "
                            f"'{component}' or one of its ancestors "
                            "(conditioned_on_z / conditioned_on_z_hat)."
                        )
                    gradients_tmp.append(
                        tf.gather(gradients_k_dim, selected_indices, axis=1)
                    )

                # (n_cells, n_latent_dims, n_selected_features)
                gradients = tf.stack(gradients_tmp, axis=1)
                scaled_gradients = 1 / steps * tf.expand_dims(z, -1) * gradients

                if unintegrated_gradients_batch is None:
                    unintegrated_gradients_batch = scaled_gradients
                else:
                    unintegrated_gradients_batch += scaled_gradients

            if reduce_features:
                # after the step loop: |.| of the integrated gradient
                unintegrated_gradients_batch = tf.reduce_mean(
                    tf.math.abs(unintegrated_gradients_batch), axis=-1, keepdims=True
                )
            integrated_gradients.append(unintegrated_gradients_batch)
        integrated_gradients = tf.concat(integrated_gradients, axis=0)

        return integrated_gradients

    def compute_attribution_target_batch(
        self,
        batch: Mapping[str, tf.Tensor],
        component: str,
        modality: str,
        with_respect_to: str,
        z_variable: Union[tf.Tensor, tf.Variable, None] = None,
    ) -> np.ndarray:
        """Compute the means of generative data in each batch with
        selected indices.

        Parameters
        ----------
        batch: Mapping[str, tf.Tensor]
            batch inputs.

        component: str
            generative result of `modality` from which component to
            used.

        modality: str
            which modality to used from the generative result of
            `component`.

        with_respect_to: str
            compute integrated gradient with respect to the latent
            representation of which component.

        z_variable: Union[tf.Tensor, tf.Variable, None], optional
            replace z of ``with_respect_to`` with provided z_variable;
            the other components keep their z. Use the original z if
            provided with None. Defaults to None.

        Returns
        -------
        np.ndarray
            the means of the generative data distribution, where index
            i specify the samples, index j specify the means of the
            data distribution of the variables.

        Raises
        ------
        KeyError
            if ``component`` is not a component of the model.

        """
        z_conditional: Dict[str, tf.Tensor] = dict()
        z_hat_conditional: Dict[str, tf.Tensor] = dict()
        for component_config in self.model.component_configs:
            component_name = component_config.name
            component_network = self.model.components.get(component_name)
            component_inputs = Model.prepare_component_inputs(
                batch=batch,
                component_config=component_config,
                target_component=component_name,
                components=self.model.components,
                z_conditional=z_conditional,
                z_hat_conditional=z_hat_conditional,
            )

            preprocessor_inputs = Component.prepare_preprocessor_inputs(
                component_inputs, component_network.encoder_modalities
            )
            preprocessor_outputs = dict(
                component_network.preprocessor(preprocessor_inputs, training=False)
            )
            z_parameters = component_network.encoder(
                preprocessor_outputs.get(component_network.preprocessor.matrix_key),
                training=False,
            )
            if component_name == with_respect_to and z_variable is not None:
                z = z_variable
            else:
                z_sampler = MultivariateNormalDiagSampler()
                z = z_sampler(z_parameters, training=False)

            z_hat = component_network.hierarchical_encode(
                component_inputs, z, training=False
            ).get(Constants.MODEL_OUTPUTS_Z_HAT)

            z_conditional.setdefault(component_name, z)
            z_hat_conditional.setdefault(component_name, z_hat)

            if component_name == component:
                size_input_name = (
                    Component.decoder_size_input(
                        component_network.decoders.get(modality)
                    )
                    if component_network.requires_libsize(modality)
                    else None
                )
                if size_input_name is not None:
                    size_key = Component.size_input_key(modality, size_input_name)
                    if size_key not in preprocessor_outputs:
                        # decoder-only modality: the preprocessor does not
                        # read it, so its library size (or depth offset)
                        # is computed apart
                        preprocessor_outputs[size_key] = (
                            component_network.compute_libsize(batch)[modality]
                        )
                decoder_inputs = Component.prepare_decoder_inputs(
                    batch=batch,
                    modality_name=modality,
                    z_hat=z_hat,
                    preprocessor_outputs=preprocessor_outputs,
                )
                decoder = component_network.decoders.get(modality)
                attribution_target = decoder.compute_attribution_target(decoder_inputs)

                return attribution_target

        raise KeyError(f"'{component}' is not a component of the model.")
