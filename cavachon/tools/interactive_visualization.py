import os
import warnings
from typing import Dict, List, Mapping, Optional, Sequence, Tuple, Union

import anndata
import muon as mu
import numpy as np
import pandas as pd
import plotly
import plotly.express as px
import plotly.graph_objects as go
import tensorflow as tf
import umap
from gseapy.gsea import Prerank
from plotly.subplots import make_subplots
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE

from cavachon.tools.attribution_analysis import AttributionAnalysis
from cavachon.tools.cluster_analysis import ClusterAnalysis
from cavachon.tools.differential_analysis import DifferentialAnalysis


class InteractiveVisualization:
    @staticmethod
    def bar(
        data: pd.DataFrame,
        x: str,
        y: str,
        group: Optional[str] = None,
        color_discrete_map: Mapping[str, str] = dict(),
        **kwargs,
    ) -> plotly.graph_objs._figure.Figure:
        """Create interactive bar plot.

        Parameters
        ----------
        data: pd.DataFrame
            input data.

        x: str
            column names in the data used as variable in X-axis.

        y: str
            column names in the data used as variable in Y-axis.

        group: Optional[str], optional
            column names in the data used to color code the groups.
            Defaults to None.

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for fig.update_layout.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.

        """
        if group:
            unique_groups = data[group].value_counts().sort_index().index
            fig = go.Figure()
            for subset in unique_groups:
                data_subset = data.loc[data[group] == subset]
                means = data_subset.groupby(x)[y].mean()
                sem = data_subset.groupby(x)[y].sem()
                if color_discrete_map.get(subset, None):
                    fig.add_trace(
                        go.Bar(
                            name=subset,
                            x=means.index,
                            y=means,
                            marker_opacity=0.7,
                            marker_line=dict(width=1, color="DarkSlateGrey"),
                            marker_color=color_discrete_map.get(subset),
                            error_y=dict(type="data", array=sem),
                        )
                    )
                else:
                    fig.add_trace(
                        go.Bar(
                            name=subset,
                            x=means.index,
                            y=means,
                            marker_opacity=0.7,
                            marker_line=dict(width=1, color="DarkSlateGrey"),
                            error_y=dict(type="data", array=sem),
                        )
                    )
            fig.update_layout(barmode="group", **kwargs)
        else:
            means = data.groupby(x)[y].mean()
            sem = data.groupby(x)[y].sem()
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Control",
                    x=means.index,
                    y=means,
                    marker_opacity=0.7,
                    marker_line=dict(width=1, color="DarkSlateGrey"),
                    error_y=dict(type="data", array=sem),
                )
            )
            fig.update_layout(**kwargs)

        return fig

    @staticmethod
    def scatter(*args, **kwargs) -> plotly.graph_objs._figure.Figure:
        """Create interactive scatter plot.

        Parameters
        ----------
        *args: Optional[Sequence[Any]], optional
            additional positional arguments for px.scatter.

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for px.scatter.


        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.

        """
        fig = px.scatter(*args, **kwargs)
        fig.update_traces(
            marker=dict(opacity=0.7, line=dict(width=1, color="DarkSlateGrey"))
        )
        fig.update_layout(legend_traceorder="normal")
        return fig

    @staticmethod
    def embedding(
        adata: anndata.AnnData,
        method: str = "tsne",
        filename: Optional[str] = None,
        use_rep: Union[str, np.ndarray] = "z",
        color: Optional[str] = None,
        title: Optional[str] = None,
        color_discrete_sequence: Optional[Sequence[str]] = None,
        force: bool = False,
        show: bool = True,
        *args,
        **kwargs,
    ) -> plotly.graph_objs._figure.Figure:
        """Create interactive visualization for the latent space.

        Parameters
        ----------
        adata: anndata.AnnData
            the AnnData used for the analysis.

        method: str, optional
            embedding method for the latent space, support 'pca',
            'umap' and 'tsne'. Defaults to 'tsne'.

        filename: Optional[str], optional
            filename to save the figure. None if disable saving.
            Defaults to None.

        use_rep: Union[str, np.array], optional
            which representation to used for the latent space. Defaults
            to 'z'. Alternatively, the array will be used if provided
            with np.array,

        color: Union[str, Sequence[str], None], optional
            column names in the adata.obs that used to color code the
            samples. Alternatively, if provided with
            `obsm_key`/`obsm_index` the color will be set to the
            `obsm_index` column from the array of
            adata.obsm[`obsm_key`]. The same color for all samples will
            be used if provided with None. Defaults to None.

        title: Optional[str], optional
            title for the figure. Defaults to `use_rep` (the obsm key),
            or 'Z' when `use_rep` is an array.

        color_discrete_sequence: Optional[Sequence[str]], optional
            the discrete color set individually for each sample. This
            will overwrite the color code from `color`. The color code
            defined from `color` argument will be used if provided with
            none. To change the color palette for `color`, use
            `color_discrete_map` instead. Defaults to None.

        force: bool, optional
            force to rerun the embedding. Defaults to False.

        show: bool, optional
            display the figure with fig.show(). Set to False in batch
            runs that only save to `filename`, so no browser is opened.
            Defaults to True.

        *args: Optional[Sequence[Any]], optional
            additional positional arguments for px.scatter.

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for px.scatter.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.

        """

        if title is None:
            title = use_rep if isinstance(use_rep, str) else "Z"

        if method not in ["pca", "tsne", "umap"]:
            message = "".join(
                (
                    f"Invalid value for method ({method}). Expected to be one of the following: ",
                    "'pca', 'tsne' or 'umap'. Set to 'tsne'.",
                )
            )
            warnings.warn(message, RuntimeWarning)
            method = "tsne"

        if color is not None:
            if color in adata.obs:
                color = adata.obs[color]
            else:
                color_obsm_key = "/".join(color.split("/")[0:-1])
                try:
                    color_obsm_column = int(color.split("/")[-1])
                except ValueError:
                    message = "".join(
                        (
                            f"{color} is not in adata.obs and is not a valid "
                            "obsm key/index. Ignoring color argument."
                        )
                    )
                    warnings.warn(message, RuntimeWarning)
                    color = None
                else:
                    if color_obsm_key in adata.obsm:
                        color = adata.obsm[color_obsm_key][:, color_obsm_column]
                    else:
                        message = "".join(
                            (
                                f"{color} is not in adata.obs, and {color_obsm_key} is not in "
                                "adata.obsm. Ignoring color argument."
                            )
                        )
                        warnings.warn(message, RuntimeWarning)
                        color = None

        if color is None:
            if color_discrete_sequence is None:
                color_discrete_sequence = ["salmon"] * adata.n_obs

        if isinstance(use_rep, np.ndarray):
            matrix = use_rep
        else:
            matrix = adata.obsm[use_rep]

        # np.ndarray has __str__ implemented. It also works if use_rep is a np.ndarray
        obsm_key = f"{use_rep}_{method}"
        if force or obsm_key not in adata.obsm.keys():
            if method == "pca":
                model = PCA(n_components=2, random_state=0)
                transformed_matrix = model.fit_transform(matrix)
            if method == "tsne":
                model = TSNE(random_state=0)
                transformed_matrix = model.fit_transform(matrix)
            if method == "umap":
                # n_jobs=1: a fixed random_state forces serial UMAP anyway;
                # setting it explicitly avoids the "n_jobs overridden" warning.
                model = umap.UMAP(
                    random_state=0, n_neighbors=30, min_dist=0.0, n_jobs=1
                )
                transformed_matrix = model.fit_transform(matrix)

            if isinstance(use_rep, str):
                adata.obsm[obsm_key] = transformed_matrix

        # in case the embedding is not called again.
        if isinstance(use_rep, str):
            transformed_matrix = adata.obsm[obsm_key]

        x = transformed_matrix[:, 0]
        y = transformed_matrix[:, 1]

        if method == "pca":
            labels = {"x": "PCA 1", "y": "PCA 2"}
        if method == "tsne":
            labels = {"x": "t-SNE 1", "y": "t-SNE 2"}
        if method == "umap":
            labels = {"x": "Umap 1", "y": "Umap 2"}

        fig = InteractiveVisualization.scatter(
            x=x,
            y=y,
            labels=labels,
            title=title,
            color=color,
            color_discrete_sequence=color_discrete_sequence,
            *args,
            **kwargs,
        )
        if show:
            fig.show()

        if filename:
            if filename.endswith("html"):
                fig.write_html(filename)
            else:
                fig.write_image(filename)

        return fig

    @staticmethod
    def neighbors_with_same_annotations(
        mdata: mu.MuData,
        model: tf.keras.Model,
        modality: str,
        use_cluster: str,
        use_rep: Union[str, np.ndarray],
        n_neighbors: Sequence[int] = list(range(5, 25)),
        filename: Optional[str] = None,
        group_by_cluster: bool = False,
        color_discrete_map: Mapping[str, str] = dict(),
        title: str = "Cluster Nearest Neighbor Analysis",
        show: bool = True,
        **kwargs,
    ) -> plotly.graph_objs._figure.Figure:
        """Create interactive visualization for nearest neighbor
        analysis.

        Parameters
        ----------
        mdata: mu.MuData
            the MuData used for the generative process.

        model: tf.keras.Model
            the trained generative model used for the generative
            process.

        modality: str
            the modality to used.

        use_cluster: str
            the column name of the clusters in the obs of modality.

        use_rep: Union[str, np.array]
            the key of obsm of modality to used to compute the distance
            within and between clusters. Alternatively, the array will
            be used if provided with np.array.

        n_neighbors: Union[int, Sequence[int]], optional
            the number of neighbors to be analyzed, Defaults to
            list(range(5, 25)).

        filename: Optional[str], optional
            filename to save the figure. None if disable saving.
            Defaults to None.

        group_by_cluster: bool, optional
            whether or not to group by the clusters. Defaults to False

        color_discrete_map: Mapping[str, str], optional
            the color palette for `group_by_cluster`. Defaults to
            dict()

        title: str, optional
            title for the figure. Defaults to 'Cluster Nearest Neighbor
            Analysis'

        show: bool, optional
            display the figure with fig.show(). Set to False in batch
            runs that only save to `filename`, so no browser is opened.
            Defaults to True.

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for fig.update_layout.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.

        """
        analysis = ClusterAnalysis(mdata, model)
        analysis_result = analysis.compute_neighbors_with_same_annotations(
            modality=modality,
            use_cluster=use_cluster,
            use_rep=use_rep,
            n_neighbors=n_neighbors,
        )

        if group_by_cluster:
            group = "Cluster"
        else:
            group = None

        fig = InteractiveVisualization.bar(
            analysis_result,
            x="Number of Neighbors",
            y="Cell Enrichment Score",
            group=group,
            title=title,
            color_discrete_map=color_discrete_map,
            xaxis_title="Number of Neighbors",
            yaxis_title="Cell Enrichment Score",
            **kwargs,
        )
        if show:
            fig.show()

        if filename:
            if filename.endswith("html"):
                fig.write_html(filename)
            else:
                fig.write_image(filename)

        return fig

    @staticmethod
    def attribution_score(
        mdata: mu.MuData,
        model: tf.keras.Model,
        component: str,
        modality: str,
        with_respect_to: List[str],
        use_cluster: str,
        steps: int = 10,
        selected_variables: Optional[Sequence[str]] = None,
        batch_size: int = 128,
        color_discrete_map: Mapping[str, str] = dict(),
        filename: Optional[str] = None,
        title: str = "Attribution Score Analysis",
        batch_effect_colnames: Optional[Dict[str, List[str]]] = None,
        distribution_names: Optional[Dict[str, str]] = None,
        batch_effect_encoders=dict(),
        show: bool = True,
        reduce_features: bool = True,
        scores_per_dim: Optional[Sequence[tf.Tensor]] = None,
        **kwargs,
    ) -> Tuple[List[plotly.graph_objs._figure.Figure], List[tf.Tensor]]:
        """Create interactive visualization for attribution score.

        Parameters
        ----------
        mdata: mu.MuData
            the MuData used for the generative process.

        model: tf.keras.Model
            the trained generative model used for the generative
            process.

        component: str
            the outputs of which component to used.

        modality: str
            which modality of the outputs of the component to used.

        with_respect_to: List[str]
            compute integrated gradient with respect to the latent
            representation of which component.

        use_cluster: str
            the column name of the clusters in the obs of modality.

        steps: int, optional
            steps in integrated gradients. Defaults to 10.

        selected_variables: Optional[Sequence[str]], optional
            the variables to used. The provided variables needs to
            match the indices of mdata[modality].var. All variables
            will be used if provided with None. Defaults to None.

        batch_size: int, optional
            batch size used for the forward pass. Defaults to 128.

        color_discrete_map: Mapping[str, str], optional
            the color palette for `group_by_cluster`. Defaults to
            dict()

        filename: Optional[str], optional
            filename to save the figure. None if disable saving. With
            more than one `with_respect_to`, each figure is saved with
            the variable appended to the name (``a.html`` becomes
            ``a_z1.html``, ``a_z2.html``). Defaults to None.

        title: str, optional
            title for the figure. Defaults to 'Attribution Score
            Analysis'

        batch_effect_colnames: Dict[str, List[str]], optional
            the batch effect columns for each modality. Defaults to
            None.

        distribution_names: Dict[str, str], optional
            the distribution names for each modality. Defaults to
            None.

        show: bool, optional
            display each figure with fig.show(). Set to False in batch
            runs that only save to `filename`, so no browser is opened.
            Defaults to True.

        reduce_features: bool, optional
            let AttributionAnalysis.compute_integrated_gradient average
            the absolute attributions over the features per batch, so
            the (n_cells, n_latent_dims, n_features) tensor is never
            kept. The score is the same either way: the mean absolute
            attribution over latent dimensions and features. Defaults
            to True.

        scores_per_dim: Sequence[tf.Tensor], optional
            precomputed output of compute_attribution_scores_per_dim
            for the same `with_respect_to`, so the integrated gradients
            are not computed again (e.g. when the per-dimension heatmap
            of attribution_score_per_dim is drawn too). Defaults to
            None: computed here.

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for fig.update_layout.

        Returns
        -------
        List[plotly.graph_objs._figure.Figure]
            interactive figure objects.

        List[tf.Tensor]
            attribution scores for each `with_respect_to` variable.
        """

        if scores_per_dim is None:
            scores_per_dim = (
                InteractiveVisualization.compute_attribution_scores_per_dim(
                    mdata=mdata,
                    model=model,
                    component=component,
                    modality=modality,
                    with_respect_to=with_respect_to,
                    steps=steps,
                    selected_variables=selected_variables,
                    batch_size=batch_size,
                    batch_effect_colnames=batch_effect_colnames,
                    distribution_names=distribution_names,
                    batch_effect_encoders=batch_effect_encoders,
                    reduce_features=reduce_features,
                )
            )
        # mean |.| over latent dims and features
        attribution_scores = [tf.reduce_mean(s, axis=1) for s in scores_per_dim]
        normalization_factor = InteractiveVisualization.attribution_normalization(
            attribution_scores
        )

        figs = []
        for wrt, _attribution_score in zip(with_respect_to, attribution_scores):
            data = pd.DataFrame(
                {
                    "X": np.ones(mdata[modality].n_obs),
                    "Cluster": mdata[modality].obs[use_cluster],
                    "Attribution Score": (
                        _attribution_score / normalization_factor
                    ).numpy(),
                }
            )

            fig = InteractiveVisualization.bar(
                data,
                x="X",
                y="Attribution Score",
                group="Cluster",
                title=f"{title} ({wrt})",
                color_discrete_map=color_discrete_map,
                xaxis_title="Cluster",
                yaxis_title="Attribution Score",
                **kwargs,
            )
            fig.update_layout(xaxis_showticklabels=False)
            if show:
                fig.show()

            if filename:
                wrt_filename = InteractiveVisualization.attribution_score_filename(
                    filename, wrt, len(with_respect_to)
                )
                if wrt_filename.endswith("html"):
                    fig.write_html(wrt_filename)
                else:
                    fig.write_image(wrt_filename)
            figs.append(fig)

        return figs, attribution_scores

    @staticmethod
    def attribution_score_filename(filename: str, wrt: str, n_wrt: int) -> str:
        """Filename of the `attribution_score` figure for `wrt`.

        With a single `with_respect_to` the filename is used as is;
        with more, `wrt` is appended to the name, so the figures don't
        overwrite each other (``a.html`` becomes ``a_z1.html``).
        """
        if n_wrt <= 1:
            return filename
        stem, extension = os.path.splitext(filename)
        return f"{stem}_{wrt.replace('/', '_')}{extension}"

    @staticmethod
    def compute_attribution_scores_per_dim(
        mdata: mu.MuData,
        model: tf.keras.Model,
        component: str,
        modality: str,
        with_respect_to: Sequence[str],
        steps: int = 10,
        selected_variables: Optional[Sequence[str]] = None,
        batch_size: int = 128,
        batch_effect_colnames: Optional[Dict[str, List[str]]] = None,
        distribution_names: Optional[Dict[str, str]] = None,
        batch_effect_encoders=dict(),
        reduce_features: bool = True,
    ) -> List[tf.Tensor]:
        """Mean absolute integrated gradient over the features, per cell
        and latent dimension, for each `with_respect_to` variable. This
        is what attribution_score (which also averages over the
        dimensions) and attribution_score_per_dim plot; compute it once
        and pass it to both as `scores_per_dim`.

        Parameters
        ----------
        mdata, model, component, modality, with_respect_to, steps,
        selected_variables, batch_size, batch_effect_colnames,
        distribution_names, batch_effect_encoders, reduce_features:
            see attribution_score.

        Returns
        -------
        List[tf.Tensor]
            one (n_cells, n_latent_dims) tensor for each
            `with_respect_to` variable.
        """
        analysis = AttributionAnalysis(
            mdata,
            model,
            batch_effect_colnames,
            distribution_names,
            batch_effect_encoders,
        )
        scores_per_dim = []
        for wrt in with_respect_to:
            integrated_gradient = analysis.compute_integrated_gradient(
                component=component,
                modality=modality,
                with_respect_to=wrt,
                steps=steps,
                selected_variables=selected_variables,
                batch_size=batch_size,
                reduce_features=reduce_features,
            )
            # mean |.| over the features (a no-op on the size-1 axis when
            # reduce_features already averaged it)
            scores_per_dim.append(
                tf.reduce_mean(tf.math.abs(integrated_gradient), axis=-1)
            )
        return scores_per_dim

    @staticmethod
    def attribution_normalization(attribution_scores: Sequence[tf.Tensor]) -> tf.Tensor:
        """Per-cell normalization factor of the attribution scores (one
        (n_cells,) tensor per `with_respect_to` variable): their sum
        when there are several, so each cell's scores sum to one, and
        ones for a single variable (raw scores)."""
        if len(attribution_scores) > 1:
            return tf.reduce_sum(tf.stack(attribution_scores), axis=0)
        return tf.ones_like(attribution_scores[0])

    @staticmethod
    def attribution_heatmap_per_dim(
        mdata: mu.MuData,
        modality: str,
        with_respect_to: Sequence[str],
        use_cluster: str,
        scores_per_dim: Sequence[tf.Tensor],
    ) -> List[pd.DataFrame]:
        """Values of the attribution_score_per_dim heatmaps: the
        attribution scores of each latent dimension (normalized as in
        attribution_score), averaged over the cells of each cluster.

        Parameters
        ----------
        mdata: mu.MuData
            the cells the scores are for (in the same order).

        modality: str
            modality whose obs holds `use_cluster`.

        with_respect_to: Sequence[str]
            the variables of `scores_per_dim`, in the same order.

        use_cluster: str
            obs column with the cluster of each cell.

        scores_per_dim: Sequence[tf.Tensor]
            one (n_cells, n_latent_dims) tensor for each
            `with_respect_to` variable (see
            compute_attribution_scores_per_dim).

        Returns
        -------
        List[pd.DataFrame]
            one (n_latent_dims, n_clusters) table for each
            `with_respect_to` variable: rows "<wrt> dim <d>", columns
            the clusters (in the order of the attribution_score bar
            plot).
        """
        normalization_factor = InteractiveVisualization.attribution_normalization(
            [tf.reduce_mean(s, axis=1) for s in scores_per_dim]
        )
        clusters = np.asarray(mdata[modality].obs[use_cluster])
        # same order as the groups of the attribution_score bar plot
        unique_clusters = pd.Series(clusters).value_counts().sort_index().index

        heatmaps = []
        for wrt, scores in zip(with_respect_to, scores_per_dim):
            normalized = (scores / normalization_factor[:, None]).numpy()
            n_dims = normalized.shape[1]
            # (n_dims, n_clusters): mean over the cells of each cluster
            values = np.stack(
                [normalized[clusters == c].mean(axis=0) for c in unique_clusters],
                axis=1,
            )
            heatmaps.append(
                pd.DataFrame(
                    values,
                    index=pd.Index(
                        [f"{wrt} dim {d}" for d in range(n_dims)],
                        name="Latent Dimension",
                    ),
                    columns=pd.Index([str(c) for c in unique_clusters], name="Cluster"),
                )
            )
        return heatmaps

    @staticmethod
    def attribution_score_per_dim(
        mdata: mu.MuData,
        model: tf.keras.Model,
        component: str,
        modality: str,
        with_respect_to: List[str],
        use_cluster: str,
        steps: int = 10,
        selected_variables: Optional[Sequence[str]] = None,
        batch_size: int = 128,
        filename: Optional[str] = None,
        title: str = "Attribution Score Analysis per Dimension",
        batch_effect_colnames: Optional[Dict[str, List[str]]] = None,
        distribution_names: Optional[Dict[str, str]] = None,
        batch_effect_encoders=dict(),
        show: bool = True,
        reduce_features: bool = True,
        scores_per_dim: Optional[Sequence[tf.Tensor]] = None,
        **kwargs,
    ) -> Tuple[List[plotly.graph_objs._figure.Figure], List[tf.Tensor]]:
        """Heatmap of the attribution score per latent dimension: the
        mean absolute integrated gradient over the features, averaged
        over the cells of each cluster (x-axis: clusters, y-axis:
        latent dimensions of `with_respect_to`). With several
        `with_respect_to` variables, each cell's scores are divided by
        the same factor as in attribution_score, so the mean over the
        dimensions of a heatmap column is the bar of attribution_score.

        Parameters
        ----------
        mdata, model, component, modality, with_respect_to, use_cluster,
        steps, selected_variables, batch_size, batch_effect_colnames,
        distribution_names, batch_effect_encoders, show,
        reduce_features, scores_per_dim:
            see attribution_score.

        filename: Optional[str], optional
            filename to save the figure. None if disable saving. With
            more than one `with_respect_to`, each figure is saved with
            the variable appended to the name. Defaults to None.

        title: str, optional
            title for the figure. Defaults to 'Attribution Score
            Analysis per Dimension'.

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for fig.update_layout.

        Returns
        -------
        List[plotly.graph_objs._figure.Figure]
            interactive figure objects.

        List[tf.Tensor]
            (n_cells, n_latent_dims) attribution scores for each
            `with_respect_to` variable (before normalization).
        """
        if scores_per_dim is None:
            scores_per_dim = (
                InteractiveVisualization.compute_attribution_scores_per_dim(
                    mdata=mdata,
                    model=model,
                    component=component,
                    modality=modality,
                    with_respect_to=with_respect_to,
                    steps=steps,
                    selected_variables=selected_variables,
                    batch_size=batch_size,
                    batch_effect_colnames=batch_effect_colnames,
                    distribution_names=distribution_names,
                    batch_effect_encoders=batch_effect_encoders,
                    reduce_features=reduce_features,
                )
            )
        heatmaps = InteractiveVisualization.attribution_heatmap_per_dim(
            mdata=mdata,
            modality=modality,
            with_respect_to=with_respect_to,
            use_cluster=use_cluster,
            scores_per_dim=scores_per_dim,
        )

        figs = []
        for wrt, heatmap in zip(with_respect_to, heatmaps):
            fig = go.Figure(
                go.Heatmap(
                    z=heatmap.to_numpy(),
                    x=list(heatmap.columns),
                    y=list(heatmap.index),
                    colorscale="Viridis",
                    colorbar=dict(title="Attribution Score"),
                )
            )
            fig.update_layout(
                title=f"{title} ({wrt})",
                xaxis_title="Cluster",
                yaxis_title="Latent Dimension",
                **kwargs,
            )
            fig.update_yaxes(autorange="reversed")
            if show:
                fig.show()

            if filename:
                wrt_filename = InteractiveVisualization.attribution_score_filename(
                    filename, wrt, len(with_respect_to)
                )
                if wrt_filename.endswith("html"):
                    fig.write_html(wrt_filename)
                else:
                    fig.write_image(wrt_filename)
            figs.append(fig)

        return figs, list(scores_per_dim)

    @staticmethod
    def radviz_vertices(n_dims: int) -> Tuple[np.ndarray, np.ndarray]:
        """Vertices of the RadViz anchors: a regular polygon on the unit
        circle whose bottom edge is horizontal.

        The first two anchors are the bottom edge (left, then right) and
        the rest follow counter-clockwise: two anchors lie on a
        horizontal line, three make a triangle with the third on top, and
        four a square.

        Parameters
        ----------
        n_dims: int
            number of anchors.

        Returns
        -------
        Tuple[np.ndarray, np.ndarray]
            x and y of each anchor.
        """
        # the bottom edge is centred under the origin: its two ends are
        # half a step (pi / n) on either side of -pi / 2
        angles = -np.pi / 2 - np.pi / n_dims + 2 * np.pi * np.arange(n_dims) / n_dims
        return np.cos(angles), np.sin(angles)

    @staticmethod
    def differential_attribution_radviz(
        data: pd.DataFrame,
        with_respect_to: List[str],
        logfc_column: str = "LogFC",
        abs_contrib_prefix: str = "abs_contrib_",
        filename: Optional[str] = None,
        title: str = "Differential Attribution RadViz",
        signed: bool = False,
        attr_prefix: str = "attr_",
        delta_column: str = "Delta",
        show: bool = True,
        **kwargs,
    ) -> plotly.graph_objs._figure.Figure:
        """Create a RadViz projection of per-component DEG attributions.

        Each component in ``with_respect_to`` is a vertex of a regular
        polygon with a horizontal bottom edge (see ``radviz_vertices``):
        two components on a horizontal line, three a triangle, four a
        square. A DEG is positioned at the weighted average of those
        vertices, using the
        absolute contributions (``abs_contrib_<component>``) as weights.
        Points are colored by the sign of the log fold-change and sized by
        its absolute value.

        With ``signed=True`` the weights keep the sign of the attributions
        relative to the change: ``w_c = attr_c * sign(Delta) / sum_c
        |attr_c|``. A gene whose components all push in the direction of
        ``Delta`` lies where it does in the absolute plot (inside the
        polygon); a component pushing against it moves the gene away from
        that component's vertex, out of the polygon (the dashed outline,
        spanned by the vertices and their mirror images, bounds the
        positions). With two components the opposite of one vertex is the
        other, so the signed plot is meant for three or more.

        Parameters
        ----------
        data: pd.DataFrame
            Attributed DEG table. Must contain a log-fold-change column
            and ``{abs_contrib_prefix}{component}`` for every component in
            ``with_respect_to``.

        with_respect_to: List[str]
            Component names to use as RadViz axes.

        logfc_column: str, optional
            Column with log fold-change values. Defaults to
            ``LogFC(A/B)``.

        abs_contrib_prefix: str, optional
            Prefix for absolute-contribution columns. Defaults to
            ``abs_contrib_``.

        signed: bool, optional
            Position the genes by the signed attributions (see above)
            instead of the absolute contributions. Defaults to False.

        attr_prefix: str, optional
            Prefix for the signed attribution columns, used when
            ``signed``. Defaults to ``attr_``.

        delta_column: str, optional
            Column with the change the attributions explain, used when
            ``signed``; without it the sign of the summed attributions is
            used. Defaults to ``Delta``.

        filename: Optional[str], optional
            Filename to save the figure. None disables saving. Defaults to
            None.

        title: str, optional
            Title for the figure. Defaults to 'Differential Attribution
            RadViz'.

        show: bool, optional
            display the figure with fig.show(). Set to False in batch
            runs that only save to `filename`, so no browser is opened.
            Defaults to True.

        **kwargs: Optional[Mapping[str, Any]], optional
            Additional arguments for ``fig.update_layout``.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            Interactive figure object.

        """
        if data.empty:
            raise ValueError("Cannot create RadViz visualization from empty data.")

        prefix = attr_prefix if signed else abs_contrib_prefix
        contrib_columns = [f"{prefix}{comp}" for comp in with_respect_to]
        missing = [col for col in contrib_columns if col not in data.columns]
        if missing:
            raise ValueError(f"Missing contribution columns: {missing}")

        vertex_x, vertex_y = InteractiveVisualization.radviz_vertices(
            len(with_respect_to)
        )

        if signed:
            weights = InteractiveVisualization.signed_radviz_weights(
                data[contrib_columns].to_numpy(dtype=float),
                (
                    data[delta_column].to_numpy(dtype=float)
                    if delta_column in data.columns
                    else None
                ),
            )
        else:
            weights = data[contrib_columns].to_numpy(dtype=float)
            weights = np.maximum(weights, 0.0)
            row_sums = weights.sum(axis=1, keepdims=True)
            row_sums = np.where(row_sums == 0, 1.0, row_sums)
            weights = weights / row_sums

        data = data.copy()
        data["radviz_x"] = weights @ vertex_x
        data["radviz_y"] = weights @ vertex_y

        if logfc_column in data.columns:
            data["Direction"] = np.where(
                data[logfc_column] >= 0, "Up in A", "Down in A"
            )
            size_values = data[logfc_column].abs()
            size_values = np.clip(size_values, a_min=0.01, a_max=None)
        else:
            data["Direction"] = "N/A"
            size_values = np.ones(len(data))

        fig = px.scatter(
            data,
            x="radviz_x",
            y="radviz_y",
            color="Direction",
            size=size_values,
            hover_name=data.index,
            hover_data=contrib_columns
            + ([logfc_column] if logfc_column in data.columns else []),
            title=title,
        )

        for i, comp in enumerate(with_respect_to):
            # labels sit at the vertices, pushed outwards so they don't
            # cover the points there
            fig.add_annotation(
                x=vertex_x[i],
                y=vertex_y[i],
                text=comp,
                showarrow=False,
                font=dict(size=14),
                xshift=20 * vertex_x[i],
                yshift=20 * vertex_y[i],
            )

        if signed:
            # the positions lie inside the hull of the vertices and their
            # mirror images
            mirrored_x = np.concatenate([vertex_x, -vertex_x])
            mirrored_y = np.concatenate([vertex_y, -vertex_y])
            order = np.argsort(np.arctan2(mirrored_y, mirrored_x))
            fig.add_trace(
                go.Scatter(
                    x=np.append(mirrored_x[order], mirrored_x[order][0]),
                    y=np.append(mirrored_y[order], mirrored_y[order][0]),
                    mode="lines",
                    line=dict(color="lightgray", width=1, dash="dash"),
                    hoverinfo="skip",
                    showlegend=False,
                )
            )

        # outline of the polygon (a segment for two components): the
        # points of the absolute plot lie inside it
        fig.add_trace(
            go.Scatter(
                x=np.append(vertex_x, vertex_x[0]),
                y=np.append(vertex_y, vertex_y[0]),
                mode="lines",
                line=dict(color="lightgray", width=1),
                hoverinfo="skip",
                showlegend=False,
            )
        )

        fig.update_layout(
            xaxis=dict(
                title="",
                scaleanchor="y",
                scaleratio=1,
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            yaxis=dict(
                title="",
                showgrid=False,
                zeroline=False,
                showticklabels=False,
            ),
            **kwargs,
        )

        if show:
            fig.show()

        if filename:
            if filename.endswith("html"):
                fig.write_html(filename)
            else:
                fig.write_image(filename)

        return fig

    @staticmethod
    def signed_radviz_weights(
        attributions: np.ndarray, delta: Optional[np.ndarray] = None
    ) -> np.ndarray:
        """Signed RadViz weights of genes x components attributions:
        ``attr * sign(delta) / sum |attr|`` per gene, so a component that
        pushes in the direction of the change gets a positive weight and
        one that pushes against it a negative weight; the absolute weights
        of a gene sum to 1 (0 for a gene without attribution). Without
        ``delta`` the sign of the summed attributions is used."""
        attributions = np.asarray(attributions, dtype=float)
        direction = np.sign(
            attributions.sum(axis=1)
            if delta is None
            else np.asarray(delta, dtype=float)
        )
        # a gene without change: the direction of the summed attributions
        direction = np.where(
            direction == 0, np.sign(attributions.sum(axis=1)), direction
        )
        direction = np.where(direction == 0, 1.0, direction)
        abs_sums = np.abs(attributions).sum(axis=1, keepdims=True)
        abs_sums = np.where(abs_sums == 0, 1.0, abs_sums)
        return attributions * direction[:, None] / abs_sums

    @staticmethod
    def differential_volcano_plot(
        differential_results: Optional[pd.DataFrame] = None,
        mdata: Optional[mu.MuData] = None,
        model: Optional[tf.keras.Model] = None,
        group_a_index: Optional[Union[pd.Index, Sequence[str]]] = None,
        group_b_index: Optional[Union[pd.Index, Sequence[str]]] = None,
        component: Optional[str] = None,
        modality: Optional[str] = None,
        significant_threshold: float = 3.2,
        filename: Optional[str] = None,
        title: str = "Volcano Plot for Differential Analysis",
        **kwargs,
    ) -> plotly.graph_objs._figure.Figure:
        """Create interactive visualization for volcano plot for
        differential analysis.

        Parameters
        ----------
        differential_results: pd.DataFrame
            result for the differential analysis.

        mdata: mu.MuData
            the MuData used for the generative process.

        model: tf.keras.Model
            the trained generative model used for the generative
            process.

        group_a_index : Union[pd.Index, Sequence[str]]
            index of group one. Needs to meet the index in the obs of
            the modality.

        group_b_index : Union[pd.Index, Sequence[str]]
            index of group two. Needs to meet the index in the obs of
            the modality.

        component : str
            generative result of `modality` from which component to
            used.

        modality : str
            which modality to used from the generative result of
            `component`.

        significant_threshold : float, optional
            threshold for significance of Bayesian factor. Defaults to
            3.2.

        filename: Optional[str], optional
            filename to save the figure. None if disable saving.
            Defaults to None.

        title: str, optional
            title for the figure. Defaults to 'Attribution Score
            Analysis'

        **kwargs: Optional[Mapping[str, Any]], optional
            additional arguments for fig.update_layout.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.

        """
        if differential_results is None:
            if component is None or modality is None:
                raise ValueError(
                    "component and modality are required when "
                    "differential_results is not provided."
                )
            analysis = DifferentialAnalysis(mdata=mdata, model=model)
            differential_results = analysis.between_two_groups(
                group_a_index=group_a_index,
                group_b_index=group_b_index,
                component=component,
                modality=modality,
            )

        differential_results["LogFC(A/B)"] = np.log(
            differential_results["Mean(A)"] / differential_results["Mean(B)"]
        )
        differential_results["K(A>B|Z)"].index = differential_results.index
        differential_results["K(A!=B|Z)"] = (
            differential_results["LogFC(A/B)"] >= 0
        ).astype(int) * differential_results["K(A>B|Z)"] - (
            differential_results["LogFC(A/B)"] < 0
        ).astype(int) * differential_results[
            "K(A>B|Z)"
        ]  # differential_results[['K(A>B|Z)', 'K(B>A|Z)']].abs().max(axis=1)
        differential_results["Significant"] = differential_results["K(A!=B|Z)"].apply(
            lambda x: "Significant" if x > significant_threshold else "Non-significant"
        )
        differential_results["Target"] = differential_results.index
        fig = InteractiveVisualization.scatter(
            differential_results,
            x="LogFC(A/B)",
            y="K(A!=B|Z)",
            color="Significant",
            labels={"x": "LogFC(A/B)", "y": "K(A!=B|Z)"},
            hover_data=["Target"],
            title=title,
            **kwargs,
        )

        fig.show()

        if filename:
            if filename.endswith("html"):
                fig.write_html(filename)
            else:
                fig.write_image(filename)

        return fig

    @staticmethod
    def prerank_ringplot(
        prerank_result: Prerank,
        metric: str = "FDR q-val",
        threshold: float = 0.05,
        filename: Optional[str] = None,
        title: str = "Ring Plot for Prerank Enrichment Analysis",
        show: bool = True,
        include_plotlyjs: Union[bool, str] = True,
    ) -> plotly.graph_objs._figure.Figure:
        """Create interactive visualization for volcano plot for
        differential analysis.

        Parameters
        ----------
        prerank_result: Prerank
            outputs of gseapy.prerank.

        metric: str, optional
            metric used to color the dot. Defaults to 'FDR q-val'.

        threshold : float, optional
            threshold of `metrics` used to filter the terms. Defaults
            to 0.05.

        filename: Optional[str], optional
            filename to save the figure. None if disable saving.
            Defaults to None.

        title: str, optional
            title for the figure. Defaults to 'Ring Plot for Prerank
            Enrichment Analysis'

        show: bool, optional
            display the figure with fig.show(). Set to False in batch
            runs that only save to `filename`, so no browser is opened.
            Defaults to True.

        include_plotlyjs: Union[bool, str], optional
            how an html `filename` gets plotly.js (``write_html``): True
            embeds the whole library (about 5 MB per file); a path
            ending in ``.js`` loads it from there instead (relative to
            the html file). Defaults to True.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.

        """
        data = prerank_result.res2d
        data = data.loc[data[metric] <= threshold]
        data = data.loc[data.index[::-1]]
        color = np.log(1 / (data[metric].values.astype(np.float32) + 1e-7))
        # gseapy writes "Gene %" as e.g. "12.35%"
        size = np.array([float(str(x).strip().rstrip("%")) for x in data["Gene %"]])

        data["Hits (%)"] = size
        data[f"log(1/{metric})"] = color

        fig = InteractiveVisualization.scatter(
            data,
            x="NES",
            y="Term",
            size="Hits (%)",
            # hard-coded to make sure Hits (%) = 100 is the max size
            size_max=21 * max(size) / 100,
            color=f"log(1/{metric})",
            color_continuous_scale="rdpu",
            labels={"x": "Normalized Enrichment Score", "y": "Term"},
            width=800,
            height=35 * len(data) + 150,
            title=title,
        )

        # add ring
        fig.add_trace(
            go.Scatter(
                x=data["NES"],
                y=data["Term"],
                marker_color="rgba(0, 0, 0, 0)",
                hoverinfo="skip",
                marker_size=30,
                mode="markers",
                showlegend=False,
            )
        )
        fig.update_traces(
            marker=dict(opacity=0.7, line=dict(width=1, color="DarkSlateGrey"))
        )

        if show:
            fig.show()

        if filename:
            if filename.endswith("html"):
                fig.write_html(filename, include_plotlyjs=include_plotlyjs)
            else:
                fig.write_image(filename)

        return fig

    @staticmethod
    def prerank_enrichment_score(
        prerank_result: Prerank,
        term: str,
        filename: Optional[str] = None,
        show: bool = True,
        include_plotlyjs: Union[bool, str] = True,
    ) -> plotly.graph_objs._figure.Figure:
        """Create interactive visualization for enrichment score for
        the provided term.

        Parameters
        ----------
        prerank_result: Prerank
            outputs of gseapy.prerank.

        term: str
            the term to used.

        filename: Optional[str], optional
            filename to save the figure. None if disable saving.
            Defaults to None.

        show: bool, optional
            display the figure with fig.show(). Set to False in batch
            runs that only save to `filename`, so no browser is opened.
            Defaults to True.

        include_plotlyjs: Union[bool, str], optional
            how an html `filename` gets plotly.js (``write_html``): True
            embeds the whole library (about 5 MB per file); a path
            ending in ``.js`` loads it from there instead (relative to
            the html file). Defaults to True.

        Returns
        -------
        plotly.graph_objs._figure.Figure
            interactive figure objects.


        """
        term_result = prerank_result.results[term]
        rank_metric = prerank_result.ranking

        indices = np.arange(len(rank_metric))
        RES = np.asarray(term_result.get("RES"))
        zero_score_index = np.abs(rank_metric.values).argmin()
        hit_indices = np.array(term_result.get("hits"))

        z_score_label = f"Zero score at {zero_score_index}"
        nes_label = f"NES: {float(term_result.get('nes')):.3f}"
        pval_label = f"Pval: {float(term_result.get('pval')):.3e}"
        fdr_label = f"FDR: {float(term_result.get('fdr')):.3e}"

        data = pd.DataFrame(
            {
                "Rank in Ordered Dataset": indices,
                "Rank List Metric": rank_metric,
                "Enrichment Score": RES,
                "color": rank_metric > 0,
                "Target": rank_metric.index,
            }
        )

        # each trace gets the targets of the rows it plots, so hover
        # labels line up with the points
        head = data.loc[indices < zero_score_index]
        tail = data.loc[indices >= zero_score_index]

        fig = make_subplots(
            rows=4, cols=1, row_heights=[0.45, 0.05, 0.05, 0.45], vertical_spacing=0.00
        )

        hover_template = "".join(
            (
                "Target: %{text}<br>Rank in Ordered Dataset: %{x}<br>Enrichment Score: %{y:.2f}"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=head["Rank in Ordered Dataset"],
                y=head["Enrichment Score"],
                text=head["Target"],
                showlegend=False,
                name="",
                marker_color="salmon",
                hovertemplate=hover_template,
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=tail["Rank in Ordered Dataset"],
                y=tail["Enrichment Score"],
                text=tail["Target"],
                showlegend=False,
                name="",
                marker_color="royalblue",
                hovertemplate=hover_template,
            ),
            row=1,
            col=1,
        )

        hover_template = "".join(("Target: %{text}<br>Rank in Ordered Dataset: %{x}"))
        marker_color = [
            "salmon" if x else "royalblue" for x in hit_indices <= zero_score_index
        ]
        fig.add_trace(
            go.Scatter(
                x=hit_indices,
                y=np.zeros_like(hit_indices),
                text=data["Target"].iloc[hit_indices],
                mode="markers",
                showlegend=False,
                name="",
                marker_color=marker_color,
                marker_symbol="line-ns-open",
                marker_size=30,
                hovertemplate=hover_template,
            ),
            row=2,
            col=1,
        )

        mid = (zero_score_index - 0) / len(data)
        fig.add_trace(
            go.Scatter(
                x=data["Rank in Ordered Dataset"],
                y=np.zeros_like(rank_metric.values),
                text=data["Target"],
                mode="markers",
                showlegend=False,
                name="",
                hovertemplate="Target: %{text}<br>Rank in Ordered Dataset: %{x}",
                marker_color=data["Rank in Ordered Dataset"],
                marker_symbol="line-ns-open",
                marker_size=30,
                marker_colorscale=[(0.0, "salmon"), (mid, "white"), (1.0, "royalblue")],
            ),
            row=3,
            col=1,
        )

        hover_template = "".join(
            (
                "Target: %{text}<br>Rank in Ordered Dataset: %{x}<br>Rank List Metric: %{y:.2f}"
            )
        )
        fig.add_trace(
            go.Scatter(
                x=head["Rank in Ordered Dataset"],
                y=head["Rank List Metric"],
                text=head["Target"],
                marker_color="salmon",
                fill="tozeroy",
                showlegend=False,
                name="",
                hovertemplate=hover_template,
            ),
            row=4,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=tail["Rank in Ordered Dataset"],
                y=tail["Rank List Metric"],
                text=tail["Target"],
                marker_color="royalblue",
                fill="tozeroy",
                showlegend=False,
                name="",
                hovertemplate=hover_template,
            ),
            row=4,
            col=1,
        )

        fig.add_trace(
            go.Scatter(
                x=[zero_score_index],
                y=[0.0],
                mode="markers+text",
                marker_color="red",
                text=[z_score_label],
                textposition="top right",
                showlegend=False,
                hoverinfo="skip",
            ),
            row=4,
            col=1,
        )

        fig.update_layout(
            title=f"{term}<br>{nes_label}, {pval_label}, {fdr_label}",
            hovermode="x unified",
            yaxis1_title="Enrichment Score",
            xaxis1_showticklabels=False,
            yaxis2_showticklabels=False,
            xaxis2_showticklabels=False,
            xaxis2_range=[0, len(indices)],
            xaxis3_showticklabels=False,
            yaxis3_showticklabels=False,
            xaxis3_range=[0, len(indices)],
            xaxis4_title="Rank in Ordered Dataset",
            yaxis4_title="Rank Metric",
            xaxis4_range=[0, len(indices)],
            width=700,
            height=700,
        )

        if show:
            fig.show()

        if filename:
            if filename.endswith("html"):
                fig.write_html(filename, include_plotlyjs=include_plotlyjs)
            else:
                fig.write_image(filename)

        return fig
