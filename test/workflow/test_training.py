"""Unit tests for Workflow.train_model, load_model_weights and predict.

Package boundary: ``cavachon.workflow``. The model, the training
scheduler and the dataloader are MagicMocks/SimpleNamespaces; os.makedirs
is a recorder (conftest). One test feeds a real tiny tf.data.Dataset to
check the shuffle/batch pipeline that train_model builds.
"""

import os
from unittest import mock

import numpy as np
import pytest
import tensorflow as tf

from test.workflow.conftest import make_config, make_workflow

# the real os.makedirs, before the conftest fixture replaces it
MAKEDIRS = os.makedirs


def fake_component():
    return mock.MagicMock(trainable=True)


def training_workflow(shuffle=False, save_weights=True):
    config = make_config()
    config.dataset.shuffle = shuffle
    config.dataset.batch_size = 32
    config.training.max_regular_training_epochs = 11
    config.model.save_weights = save_weights
    wf = make_workflow(config)
    wf.mdata.n_obs = 1234
    wf.model.name = "my_model"
    wf.model.components = {"a": fake_component(), "b": fake_component()}
    return wf


# --------------------------------------------------------------------------
# train_model
# --------------------------------------------------------------------------


def test_train_model_without_shuffle_batches_and_fits():
    wf = training_workflow(shuffle=False)
    dataset = wf.dataloader.dataset

    wf.train_model()

    dataset.shuffle.assert_not_called()
    dataset.batch.assert_called_once_with(32)
    wf.train_scheduler.fit.assert_called_once_with(
        dataset.batch.return_value, epochs=11
    )
    assert wf.train_history is wf.train_scheduler.fit.return_value


def test_train_model_with_shuffle_uses_n_obs_buffer():
    wf = training_workflow(shuffle=True)
    dataset = wf.dataloader.dataset

    wf.train_model()

    dataset.shuffle.assert_called_once_with(1234)
    dataset.batch.assert_not_called()
    dataset.shuffle.return_value.batch.assert_called_once_with(32)
    wf.train_scheduler.fit.assert_called_once_with(
        dataset.shuffle.return_value.batch.return_value, epochs=11
    )


@pytest.mark.parametrize("shuffle", [False, True])
def test_train_model_real_dataset_pipeline(shuffle):
    wf = training_workflow(shuffle=shuffle)
    wf.config.dataset.batch_size = 4
    wf.mdata.n_obs = 10
    wf.dataloader.dataset = tf.data.Dataset.range(10)
    seen = {}

    def fit(x, epochs):
        seen["batches"] = [b.numpy() for b in x]
        return ["history"]

    wf.train_scheduler.fit.side_effect = fit
    wf.train_model()

    sizes = [len(b) for b in seen["batches"]]
    assert sizes == [4, 4, 2]
    values = np.concatenate(seen["batches"])
    assert sorted(values.tolist()) == list(range(10))
    if not shuffle:
        assert values.tolist() == list(range(10))
    assert wf.train_history == ["history"]


def test_train_model_saves_weights_when_enabled(makedirs):
    wf = training_workflow(save_weights=True)
    manager = mock.Mock()
    manager.attach_mock(makedirs, "makedirs")
    manager.attach_mock(wf.model.save_weights, "save_weights")

    wf.train_model()

    assert manager.mock_calls == [
        mock.call.makedirs("/ckpt", exist_ok=True),
        mock.call.save_weights("/ckpt/my_model.weights.h5"),
    ]


def test_train_model_does_not_save_when_disabled(makedirs):
    wf = training_workflow(save_weights=False)
    wf.train_model()

    makedirs.assert_not_called()
    wf.model.save_weights.assert_not_called()


def test_train_model_saves_after_fit(makedirs):
    wf = training_workflow(save_weights=True)
    manager = mock.Mock()
    manager.attach_mock(wf.train_scheduler.fit, "fit")
    manager.attach_mock(wf.model.save_weights, "save_weights")

    wf.train_model()

    assert [c[0] for c in manager.mock_calls] == ["fit", "save_weights"]


def test_train_model_copies_the_mlflow_runs_after_saving(makedirs, monkeypatch):
    wf = training_workflow(save_weights=True)
    wf.train_scheduler.mlflow_runs = [("exp", "run")]
    manager = mock.Mock()
    manager.attach_mock(wf.model.save_weights, "save_weights")
    save_runs = mock.MagicMock()
    monkeypatch.setattr(wf, "save_mlflow_runs", save_runs)
    manager.attach_mock(save_runs, "save_mlflow_runs")

    wf.train_model()

    assert manager.mock_calls == [
        mock.call.save_weights("/ckpt/my_model.weights.h5"),
        mock.call.save_mlflow_runs([("exp", "run")]),
    ]


def test_train_model_freezes_components_and_finishes_scalers():
    wf = training_workflow()
    wf.train_model()

    for component in wf.model.components.values():
        assert component.trainable is False
        component.set_progressive_scaler_iteration.assert_called_once_with(
            current_iteration=1.0, total_iterations=1.0
        )
    assert wf.model.compile.called


# --------------------------------------------------------------------------
# load_model_weights
# --------------------------------------------------------------------------


def test_load_model_weights_path():
    wf = make_workflow()
    wf.model.name = "my_model"
    wf.load_model_weights()
    wf.model.load_weights.assert_called_once_with("/ckpt/my_model.weights.h5")


@pytest.mark.parametrize("error", [OSError("nope"), FileNotFoundError("missing")])
def test_load_model_weights_warns_on_os_error(error):
    wf = make_workflow()
    wf.model.load_weights.side_effect = error

    with pytest.warns(RuntimeWarning) as record:
        assert wf.load_model_weights() is None

    assert len(record) == 1
    assert str(record[0].message) == "Cannot load the pretrained weights in /ckpt."


def test_load_model_weights_other_errors_propagate():
    wf = make_workflow()
    wf.model.load_weights.side_effect = ValueError("shape mismatch")
    with pytest.raises(ValueError, match="shape mismatch"):
        wf.load_model_weights()


# --------------------------------------------------------------------------
# predict
# --------------------------------------------------------------------------


def test_predict_freezes_compiles_and_stores_outputs():
    config = make_config()
    config.dataset.batch_size = 99
    wf = make_workflow(config)
    wf.model.trainable = True
    manager = mock.Mock()
    manager.attach_mock(wf.model.compile, "compile")
    manager.attach_mock(wf.model.predict, "predict")

    wf.predict()

    assert wf.model.trainable is False
    assert manager.mock_calls == [
        mock.call.compile(),
        mock.call.predict(wf.mdata, batch_size=99),
    ]
    assert wf.outputs is wf.model.predict.return_value


# --------------------------------------------------------------------------
# save_mlflow_runs
# --------------------------------------------------------------------------


def mlflow_store(root):
    """A file store with one experiment and three runs."""
    experiment = root / "store" / "123"
    for run in ("old", "run-a", "run-b"):
        (experiment / run / "metrics").mkdir(parents=True)
        (experiment / run / "metrics" / "loss").write_text(f"{run} 1 0\n")
        (experiment / run / "meta.yaml").write_text(f"run_id: {run}\n")
    (experiment / "meta.yaml").write_text("experiment_id: '123'\nname: my_model\n")
    return root / "store"


def io_workflow(tmp_path, monkeypatch=None):
    if monkeypatch is not None:
        # shutil.copytree makes the run folders with os.makedirs
        monkeypatch.setattr(os, "makedirs", MAKEDIRS)
    config = make_config()
    config.io.outdir = str(tmp_path / "out")
    return make_workflow(config)


def test_save_mlflow_runs_copies_only_this_training(tmp_path, monkeypatch):
    import mlflow

    store = mlflow_store(tmp_path)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: f"file://{store}")
    wf = io_workflow(tmp_path, monkeypatch)

    target = wf.save_mlflow_runs([("123", "run-a"), ("123", "run-b")])

    assert target == str(tmp_path / "out" / "mlruns")
    copied = tmp_path / "out" / "mlruns" / "123"
    assert sorted(p.name for p in copied.iterdir()) == ["meta.yaml", "run-a", "run-b"]
    assert (copied / "meta.yaml").read_text() == (
        store / "123" / "meta.yaml"
    ).read_text()
    assert (copied / "run-b" / "metrics" / "loss").read_text() == "run-b 1 0\n"


def test_save_mlflow_runs_plain_path_store(tmp_path, monkeypatch):
    import mlflow

    store = mlflow_store(tmp_path)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: str(store))
    io_workflow(tmp_path, monkeypatch).save_mlflow_runs([("123", "old")])
    assert (tmp_path / "out" / "mlruns" / "123" / "old" / "meta.yaml").exists()


def test_save_mlflow_runs_nothing_to_copy(tmp_path):
    assert io_workflow(tmp_path).save_mlflow_runs([]) is None
    assert not (tmp_path / "out").exists()


def test_save_mlflow_runs_remote_store_warns(tmp_path, monkeypatch):
    import mlflow

    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: "sqlite:///mlflow.db")
    with pytest.warns(RuntimeWarning, match="not a local folder"):
        assert io_workflow(tmp_path).save_mlflow_runs([("1", "r")]) is None


def test_save_mlflow_runs_missing_run_warns(tmp_path, monkeypatch):
    import mlflow

    store = mlflow_store(tmp_path)
    monkeypatch.setattr(mlflow, "get_tracking_uri", lambda: f"file://{store}")
    with pytest.warns(RuntimeWarning, match="Failed to copy the MLflow runs"):
        assert (
            io_workflow(tmp_path, monkeypatch).save_mlflow_runs([("123", "gone")])
            is None
        )
