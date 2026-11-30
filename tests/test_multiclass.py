"""Multiclass runs: parameters, fit_multiclass and the MulticlassExperiment accessors."""

import random
from pathlib import Path

import pytest

CLASSES = ["alpha", "beta", "gamma"]
N_FEATURES = 12
N_PER_CLASS = {"train": 20, "test": 8}


def _write_split(folder: Path, name: str, rng: random.Random) -> None:
    """Three classes, each marked by two features that are high only in that class."""
    samples, labels = [], []
    for c, label in enumerate(CLASSES):
        for i in range(N_PER_CLASS[name]):
            samples.append(f"{name}_{label}_{i}")
            labels.append(c)
    rows = []
    for f in range(N_FEATURES):
        marker_of = f // 2 if f < 6 else None
        values = []
        for c in labels:
            level = 5.0 if marker_of == c else 1.0
            values.append(f"{level + rng.random():.4f}")
        rows.append(f"feature_{f}\t" + "\t".join(values))
    (folder / f"X{name}.tsv").write_text("feature\t" + "\t".join(samples) + "\n" + "\n".join(rows) + "\n")
    (folder / f"Y{name}.tsv").write_text(
        "sample\tclass\n" + "".join(f"{s}\t{CLASSES[c]}\n" for s, c in zip(samples, labels))
    )


@pytest.fixture()
def config(tmp_path: Path) -> Path:
    rng = random.Random(7)
    _write_split(tmp_path, "train", rng)
    _write_split(tmp_path, "test", rng)
    cfg = tmp_path / "param.yaml"
    cfg.write_text(
        f"""
general:
  seed: 42
  task: multiclass
  algo: beam
  language: bin,ter
  data_type: raw
  thread_number: 2
  log_level: warning
data:
  X: "{tmp_path / 'Xtrain.tsv'}"
  y: "{tmp_path / 'Ytrain.tsv'}"
  Xtest: "{tmp_path / 'Xtest.tsv'}"
  ytest: "{tmp_path / 'Ytest.tsv'}"
  features_in_rows: true
  holdout_ratio: 0.0
  feature_minimal_prevalence_pct: 0
  classes: ["alpha", "beta", "gamma"]
beam:
  method: LimitedExhaustive
  k_start: 1
  k_stop: 2
  best_models_criterion: 10
  max_nb_of_models: 500
"""
    )
    return cfg


def test_multiclass_parameters_are_accepted():
    from gpredomicspy import Param

    p = Param()
    p.set_string("task", "multiclass")
    p.set_string("multiclass_strategy", "ova")
    p.set_string("multiclass_aggregation", "maximization")
    with pytest.raises(ValueError):
        p.set_string("multiclass_strategy", "pairs")
    with pytest.raises(ValueError):
        p.set_string("task", "ordinal")


def test_fit_refuses_a_multiclass_task_and_fit_multiclass_a_binary_one(config):
    from gpredomicspy import Param, fit, fit_multiclass

    p = Param()
    p.load(str(config))
    with pytest.raises(ValueError, match="fit_multiclass"):
        fit(p)

    with pytest.raises(ValueError, match="multiclass"):
        fit_multiclass(Param())


def test_cross_validation(config):
    from gpredomicspy import Param, fit_multiclass

    p = Param()
    p.load(str(config))
    assert fit_multiclass(p).cv() is None

    p.set_bool("cv", True)
    p.set("outer_folds", 4)
    cv = fit_multiclass(p).cv()
    assert len(cv["folds"]) == 4
    assert sum(f["valid"]["n"] for f in cv["folds"]) == 60
    for fold in cv["folds"]:
        assert fold["train"]["n"] + fold["valid"]["n"] == 60
        assert fold["k"] == len(fold["features"]) > 0
    mean = sum(f["valid"]["accuracy"] for f in cv["folds"]) / 4
    assert cv["accuracy"]["mean"] == pytest.approx(mean)
    assert cv["accuracy"]["sd"] >= 0 and cv["train_accuracy"]["mean"] == 1.0


def test_sharing_regimes(config):
    from gpredomicspy import Param, fit_multiclass

    p = Param()
    p.load(str(config))
    free = fit_multiclass(p)
    assert free.sharing() == "unconstrained" and free.core_features() == []
    union = sorted({f for sub in free.submodels() for f in sub["individual"].get_features()})

    p.set_string("multiclass_sharing", "fully_constrained")
    full = fit_multiclass(p)
    assert full.sharing() == "fully_constrained"
    assert full.core_features() == union
    for sub in full.submodels():
        assert sorted(sub["individual"].get_features()) == union

    with pytest.raises(ValueError):
        p.set_string("multiclass_sharing", "partly")


@pytest.mark.parametrize("strategy,n_submodels", [("ovo", 3), ("ova", 3)])
def test_fit_multiclass_separates_three_marked_classes(config, strategy, n_submodels):
    from gpredomicspy import Individual, Param, fit_multiclass

    p = Param()
    p.load(str(config))
    p.set_string("multiclass_strategy", strategy)
    exp = fit_multiclass(p)

    assert exp.classes() == CLASSES
    assert exp.class_priors() == pytest.approx([1 / 3] * 3)
    assert exp.strategy() == strategy
    assert exp.aggregation() == "vote_tie_break"
    assert exp.submodel_count() == n_submodels

    subs = exp.submodels()
    assert len(subs) == n_submodels
    for sub in subs:
        assert sub["positive_label"] == CLASSES[sub["positive"]]
        if strategy == "ovo":
            assert sub["negative_label"] == CLASSES[sub["negative"]]
            assert sub["positive"] > sub["negative"]
        else:
            assert sub["negative"] is None and sub["negative_label"] is None
        assert isinstance(sub["individual"], Individual)
        assert sub["individual"].get_features()
        assert sub["margin_sd"] > 0

    # the model features are the union of the sub-models', and each sub-model
    # relies on at least one of the six class markers
    names = exp.feature_names()
    used = set()
    for sub in subs:
        features = set(sub["individual"].get_features())
        assert any(int(names[f].split("_")[1]) < 6 for f in features)
        used |= features
    assert exp.features() == sorted(used)

    train, test = exp.train_metrics(), exp.test_metrics()
    assert train["n"] == 60 and test["n"] == 24
    assert train["accuracy"] == 1.0
    assert test["accuracy"] == 1.0
    assert test["macro_f1"] == 1.0
    assert test["confusion"] == [[8, 0, 0], [0, 8, 0], [0, 0, 8]]
    assert len(test["recall"]) == 3 and len(test["submodel_auc"]) == n_submodels

    assert exp.predict_test() == [int(v) for v in exp.test_labels()]
    assert exp.predict_train() == [int(v) for v in exp.train_labels()]
    assert len(exp.sample_names()) == 60 and len(exp.test_sample_names()) == 24

    # the binary run behind a sub-model is reachable
    assert len(exp.sub_experiment(0).best_population()) > 0
    with pytest.raises(ValueError):
        exp.sub_experiment(n_submodels)
    assert "Multiclass" in exp.display_results()


def test_save_and_load_round_trip(config, tmp_path):
    from gpredomicspy import MulticlassExperiment, Param, fit_multiclass

    p = Param()
    p.load(str(config))
    exp = fit_multiclass(p)
    path = tmp_path / "experiment.json"
    exp.save(str(path))
    again = MulticlassExperiment.load(str(path))
    assert again.classes() == exp.classes()
    assert again.predict_test() == exp.predict_test()
    assert again.test_metrics() == exp.test_metrics()
    with pytest.raises(ValueError):
        MulticlassExperiment.load(str(tmp_path / "missing.json"))


def test_zscore_submodels_carry_their_training_statistics(config):
    from gpredomicspy import Param, fit_multiclass

    p = Param()
    p.load(str(config))
    p.set_string("data_type", "zscore")
    exp = fit_multiclass(p)
    for sub in exp.submodels():
        features = set(sub["individual"].get_features())
        assert sub["individual"].get_metrics()["data_type"] == "zscore"
        assert set(sub["feature_means"]) == features == set(sub["feature_stds"])
        assert all(sd > 0 for sd in sub["feature_stds"].values())

    p.set_string("data_type", "raw")
    for sub in fit_multiclass(p).submodels():
        assert sub["feature_means"] == {} and sub["feature_stds"] == {}
