import pytest
from pydantic import ValidationError

from cavachon.config import OptimizerConfig, TrainingConfig
from cavachon.config.training_config import EarlyStoppingConfig


def test_defaults():
    t = TrainingConfig()
    assert isinstance(t.optimizer, OptimizerConfig)
    assert t.optimizer.name == "adam"
    assert t.optimizer.learning_rate == pytest.approx(1e-4)
    assert t.max_regular_training_epochs == 500
    assert t.n_parent_annealing_epochs == 1
    assert t.n_kl_annealing_epochs == 25
    assert t.enable_kmeans_init is True
    assert t.learn_z_hat_priors is False
    assert t.kl_annealing_ratio == (0.5, 0.2, 0.3)
    assert t.n_z_hat_annealing_epochs == 0
    assert t.n_z_hat_training_epochs == 0
    assert t.z_hat_kl_weight == 1.0
    assert t.train is True
    assert t.early_stopping is True
    assert t.deterministic_parents is True


def test_optimizer_not_shared():
    a, b = TrainingConfig(), TrainingConfig()
    assert a.optimizer is not b.optimizer
    a.optimizer.learning_rate = 1.0
    assert b.optimizer.learning_rate == pytest.approx(1e-4)


def test_partial_optimizer_fills_defaults():
    t = TrainingConfig(optimizer={"learning_rate": "5e-4"})
    assert t.optimizer.name == "adam"
    assert t.optimizer.learning_rate == pytest.approx(5e-4)


# regression: the default optimizer is no longer injected into the caller's dict
def test_default_optimizer_validator_does_not_mutate_input():
    data = {"train": False}
    t = TrainingConfig.model_validate(data)
    assert data == {"train": False}
    assert t.optimizer.name == "adam"


def test_early_stopping_bool_and_dict():
    assert TrainingConfig(early_stopping=False).early_stopping is False
    es = TrainingConfig(early_stopping={"patience": 3}).early_stopping
    assert isinstance(es, EarlyStoppingConfig)
    assert (es.monitor, es.mode, es.patience) == ("loss", "min", 3)


def test_early_stopping_config_defaults():
    es = EarlyStoppingConfig()
    assert (es.monitor, es.mode, es.patience, es.min_delta) == ("loss", "min", 25, 5.0)


def test_early_stopping_min_delta_configurable():
    es = TrainingConfig(
        early_stopping={"min_delta": 0.5, "patience": 50}
    ).early_stopping
    assert (es.min_delta, es.patience) == (0.5, 50)


@pytest.mark.parametrize("mode", ["min", "max", "auto"])
def test_early_stopping_valid_modes(mode):
    assert EarlyStoppingConfig(mode=mode).mode == mode


@pytest.mark.parametrize(
    "field,value", [("mode", "minimum"), ("patience", -1), ("min_delta", -0.1)]
)
def test_early_stopping_invalid_values_rejected(field, value):
    with pytest.raises(ValidationError):
        EarlyStoppingConfig(**{field: value})


def test_early_stopping_known_fields_do_not_warn():
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        EarlyStoppingConfig(monitor="loss", mode="min", patience=3, min_delta=1.0)


def test_kl_annealing_ratio_length_checked():
    with pytest.raises(ValidationError):
        TrainingConfig(kl_annealing_ratio=[1.0])
    assert TrainingConfig(kl_annealing_ratio=[1, 0, 0]).kl_annealing_ratio == (
        1.0,
        0.0,
        0.0,
    )


def test_type_errors():
    with pytest.raises(ValidationError):
        TrainingConfig(max_regular_training_epochs="lots")
    with pytest.raises(ValidationError):
        TrainingConfig(train="maybe")


@pytest.mark.parametrize(
    "field,value",
    [
        ("max_regular_training_epochs", -1),
        ("n_parent_annealing_epochs", -1),
        ("n_kl_annealing_epochs", -1),
        ("n_z_hat_annealing_epochs", -1),
        ("n_z_hat_training_epochs", -1),
        ("z_hat_kl_weight", -1.0),
        ("kl_annealing_ratio", (-0.2, 0.7, 0.5)),
        ("kl_annealing_ratio", (0.3, 0.3, 0.3)),
    ],
)
def test_invalid_training_values_rejected(field, value):
    # regression: negative epochs/ratios were accepted
    with pytest.raises(ValidationError):
        TrainingConfig(**{field: value})
