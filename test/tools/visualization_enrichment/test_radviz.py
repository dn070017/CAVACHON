"""Unit tests for InteractiveVisualization.differential_attribution_radviz."""

import numpy as np
import pandas as pd
import pytest

from cavachon.tools.interactive_visualization import InteractiveVisualization

WRT = ["c0", "c1", "c2", "c3"]


@pytest.fixture
def data():
    return pd.DataFrame(
        {
            "abs_contrib_c0": [1.0, 0.0, 1.0, 0.0, -2.0],
            "abs_contrib_c1": [0.0, 1.0, 0.0, 0.0, 0.0],
            "abs_contrib_c2": [0.0, 0.0, 1.0, 0.0, 0.0],
            "abs_contrib_c3": [0.0, 1.0, 0.0, 0.0, 1.0],
            "LogFC": [2.0, -1.0, 0.0, 0.001, -0.5],
        },
        index=["g0", "g1", "g2", "g3", "g4"],
    )


def points(fig):
    """Map gene -> (x, y, direction, marker size) over the px traces."""
    out = {}
    for trace in fig.data:
        if trace.hovertext is None:
            continue
        for i, gene in enumerate(trace.hovertext):
            out[gene] = (trace.x[i], trace.y[i], trace.name, trace.marker.size[i])
    return out


def triangle_data(attr, delta):
    attr = np.asarray(attr, dtype=float)
    return pd.DataFrame(
        {
            **{f"attr_t{i}": attr[:, i] for i in range(3)},
            **{f"abs_contrib_t{i}": np.abs(attr[:, i]) for i in range(3)},
            "Delta": delta,
            "LogFC": delta,
        },
        index=[f"g{i}" for i in range(len(attr))],
    )


class TestSigned:
    WRT3 = ["t0", "t1", "t2"]

    def test_weights_follow_the_direction_of_the_change(self):
        weights = InteractiveVisualization.signed_radviz_weights(
            np.array([[2.0, 1.0, 1.0], [-2.0, -1.0, 1.0], [0.0, 0.0, 0.0]]),
            np.array([4.0, -2.0, 0.0]),
        )
        np.testing.assert_allclose(
            weights,
            [[0.5, 0.25, 0.25], [0.5, 0.25, -0.25], [0.0, 0.0, 0.0]],
        )

    def test_without_delta_the_summed_attributions_give_the_direction(self):
        weights = InteractiveVisualization.signed_radviz_weights(
            np.array([[-3.0, 1.0]])
        )
        np.testing.assert_allclose(weights, [[0.75, -0.25]])

    def test_agreeing_components_match_the_absolute_plot(self):
        data = triangle_data([[1.0, 2.0, 1.0], [-1.0, -1.0, -2.0]], [4.0, -4.0])
        absolute = points(
            InteractiveVisualization.differential_attribution_radviz(
                data, self.WRT3, show=False
            )
        )
        signed = points(
            InteractiveVisualization.differential_attribution_radviz(
                data, self.WRT3, show=False, signed=True
            )
        )
        for gene in data.index:
            assert signed[gene][:2] == pytest.approx(absolute[gene][:2])

    def test_an_opposing_component_moves_the_gene_out_of_the_triangle(self):
        # t0 and t1 drive the change, t2 pushes against it
        data = triangle_data([[2.0, 2.0, -1.0], [2.0, 2.0, 0.0]], [3.0, 4.0])
        pts = points(
            InteractiveVisualization.differential_attribution_radviz(
                data, self.WRT3, show=False, signed=True
            )
        )
        vx, vy = InteractiveVisualization.radviz_vertices(3)
        # without t2: the midpoint of the bottom edge; with it: below
        assert pts["g1"][:2] == pytest.approx((0.0, vy[0]))
        assert pts["g0"][0] == pytest.approx(0.0, abs=1e-12)
        assert pts["g0"][1] < vy[0]
        np.testing.assert_allclose(
            pts["g0"][:2], np.array([0.4, 0.4, -0.2]) @ np.c_[vx, vy]
        )

    def test_signed_needs_the_attribution_columns(self, data):
        with pytest.raises(ValueError, match="attr_c0"):
            InteractiveVisualization.differential_attribution_radviz(
                data, WRT, signed=True
            )

    def test_signed_draws_the_mirrored_outline(self):
        data = triangle_data([[1.0, 1.0, 1.0]], [3.0])
        fig = InteractiveVisualization.differential_attribution_radviz(
            data, self.WRT3, show=False, signed=True
        )
        dashed = [t for t in fig.data if t.mode == "lines" and t.line.dash == "dash"]
        assert len(dashed) == 1
        assert len(dashed[0].x) == 7  # hexagon, closed
        assert max(np.hypot(dashed[0].x, dashed[0].y)) == pytest.approx(1.0)


class TestValidation:
    def test_empty_raises(self, data):
        with pytest.raises(ValueError, match="empty"):
            InteractiveVisualization.differential_attribution_radviz(data.iloc[:0], WRT)

    def test_missing_columns_raise(self, data):
        with pytest.raises(ValueError, match="abs_contrib_zz"):
            InteractiveVisualization.differential_attribution_radviz(data, ["c0", "zz"])


class TestProjection:
    def test_positions(self, data):
        fig = InteractiveVisualization.differential_attribution_radviz(data, WRT)
        pts = points(fig)
        # square: c0 bottom-left, c1 bottom-right, c2 top-right, c3 top-left
        h = np.sqrt(0.5)
        assert pts["g0"][:2] == pytest.approx((-h, -h))
        assert pts["g1"][:2] == pytest.approx((0.0, 0.0), abs=1e-12)  # c1 + c3
        assert pts["g2"][:2] == pytest.approx((0.0, 0.0), abs=1e-12)  # c0 + c2
        # all-zero weights -> origin
        assert pts["g3"][:2] == pytest.approx((0.0, 0.0))
        # negative weights are clipped to 0 -> only c3 counts
        assert pts["g4"][:2] == pytest.approx((-h, h))

    def test_direction_and_size(self, data):
        fig = InteractiveVisualization.differential_attribution_radviz(data, WRT)
        pts = points(fig)
        assert {g: p[2] for g, p in pts.items()} == {
            "g0": "Up in A",
            "g1": "Down in A",
            "g2": "Up in A",
            "g3": "Up in A",
            "g4": "Down in A",
        }
        sizes = {g: p[3] for g, p in pts.items()}
        assert sizes == pytest.approx(
            {"g0": 2.0, "g1": 1.0, "g2": 0.01, "g3": 0.01, "g4": 0.5}
        )

    def test_without_logfc_column(self, data):
        fig = InteractiveVisualization.differential_attribution_radviz(
            data.drop(columns="LogFC"), WRT
        )
        pts = points(fig)
        assert {p[2] for p in pts.values()} == {"N/A"}
        assert {p[3] for p in pts.values()} == {1.0}

    def test_custom_columns(self, data):
        renamed = data.rename(
            columns=lambda c: c.replace("abs_contrib_", "w_").replace("LogFC", "lfc")
        )
        fig = InteractiveVisualization.differential_attribution_radviz(
            renamed, WRT, logfc_column="lfc", abs_contrib_prefix="w_"
        )
        assert points(fig)["g1"][2] == "Down in A"

    def test_does_not_mutate_input(self, data):
        before = data.copy()
        InteractiveVisualization.differential_attribution_radviz(data, WRT)
        pd.testing.assert_frame_equal(data, before)


class TestVertices:
    def test_two_components_lie_on_a_horizontal_line(self):
        x, y = InteractiveVisualization.radviz_vertices(2)
        np.testing.assert_allclose(x, [-1.0, 1.0], atol=1e-12)
        np.testing.assert_allclose(y, [0.0, 0.0], atol=1e-12)

    def test_three_components_make_a_triangle_with_a_flat_bottom(self):
        x, y = InteractiveVisualization.radviz_vertices(3)
        # bottom-left, bottom-right, then the apex above their midpoint
        np.testing.assert_allclose(x, [-np.sqrt(0.75), np.sqrt(0.75), 0.0], atol=1e-12)
        np.testing.assert_allclose(y, [-0.5, -0.5, 1.0], atol=1e-12)

    def test_four_components_make_a_square(self):
        x, y = InteractiveVisualization.radviz_vertices(4)
        h = np.sqrt(0.5)
        np.testing.assert_allclose(x, [-h, h, h, -h], atol=1e-12)
        np.testing.assert_allclose(y, [-h, -h, h, h], atol=1e-12)

    @pytest.mark.parametrize("n_dims", [2, 3, 4, 5, 6, 7])
    def test_bottom_edge_is_horizontal_and_lowest(self, n_dims):
        x, y = InteractiveVisualization.radviz_vertices(n_dims)
        np.testing.assert_allclose(np.hypot(x, y), 1.0)
        assert y[0] == pytest.approx(y[1])
        assert x[0] < x[1]
        assert y[0] == pytest.approx(y.min())
        # a regular polygon: equal edges
        edges = np.hypot(np.diff(np.append(x, x[0])), np.diff(np.append(y, y[0])))
        if n_dims > 2:
            np.testing.assert_allclose(edges, edges[0])


class TestDecorations:
    def test_annotations_circle_and_layout(self, data):
        fig = InteractiveVisualization.differential_attribution_radviz(
            data, WRT, title="R", width=500
        )
        assert [a.text for a in fig.layout.annotations] == WRT
        h = np.sqrt(0.5)
        assert fig.layout.annotations[1].x == pytest.approx(h)
        assert fig.layout.annotations[1].y == pytest.approx(-h)
        # labels are pushed outwards from the vertex
        assert fig.layout.annotations[1].xshift > 0
        assert fig.layout.annotations[1].yshift < 0
        outline = fig.data[-1]
        assert outline.mode == "lines"
        assert outline.showlegend is False
        # the closed square through the vertices
        x, y = InteractiveVisualization.radviz_vertices(4)
        np.testing.assert_allclose(outline.x, np.append(x, x[0]))
        np.testing.assert_allclose(outline.y, np.append(y, y[0]))
        assert fig.layout.title.text == "R"
        assert fig.layout.width == 500
        assert fig.layout.xaxis.scaleanchor == "y"
        assert fig.layout.xaxis.showticklabels is False

    @pytest.mark.parametrize(
        "filename,html,image", [(None, 0, 0), ("r.html", 1, 0), ("r.png", 0, 1)]
    )
    def test_saving(self, data, figure_io, filename, html, image):
        InteractiveVisualization.differential_attribution_radviz(
            data, WRT, filename=filename
        )
        assert [c[1] for c in figure_io.write_html.calls] == [(filename,)] * html
        assert [c[1] for c in figure_io.write_image.calls] == [(filename,)] * image
        assert len(figure_io.show.calls) == 1

    def test_show_false_still_saves(self, data, figure_io):
        # batch runs only save the file; fig.show() would open a browser
        InteractiveVisualization.differential_attribution_radviz(
            data, WRT, filename="r.html", show=False
        )
        assert len(figure_io.write_html.calls) == 1
        assert len(figure_io.show.calls) == 0
