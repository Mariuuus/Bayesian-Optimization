import pandas as pd
import numpy as np
import pytest

import logging
import model
import train
import recommend
import os

RAN_SEED = 42 # we need this for reproducibility

@pytest.fixture
def strategy_with_candidates(seed=RAN_SEED):
    strategy_dm, strategy = model.generate_strategy()
    candidates = strategy.domain.inputs.sample(3, seed=seed)
    strategy.set_candidates(candidates)
    yield strategy_dm, strategy

@pytest.fixture
def setup_strategy():
    strategy_dm, strategy = model.generate_strategy()
    yield strategy_dm, strategy

@pytest.fixture
def tmp_proj_path(tmp_path):
    path = tmp_path / "project-data"
    if not os.path.exists(path):
        os.makedirs(path)
    yield path

@pytest.fixture
def saved_fresh_model(tmp_proj_path, setup_strategy):
    strategy_dm, strategy = setup_strategy
    path = tmp_proj_path
    model.save_model(strategy, strategy_dm, tmp_proj_path)
    yield path, strategy_dm, strategy

@pytest.fixture
def saved_trained_model(tmp_backup_path, saved_fresh_model):
    '''
    Checkpoint: a model trained on random training data and saved in a temporary project folder.
    '''
    path, strategy_dm, strategy = saved_fresh_model
    add_random_training_data(strategy)
    model.save_model(strategy, strategy_dm, path)

    # NOTE: this depends on train.train(), so if train() is broken, all tests using this fixture fail too.
    # It uses its own backup subfolder, to isolate the test cases
    train.train(project_path=path, backup_path=tmp_backup_path / "checkpoint")

    # train() only changes the files, so the trained strategy has to be loaded again
    trained_strategy, trained_strategy_dm = model.load_model(path)
    yield path, trained_strategy_dm, trained_strategy

@pytest.fixture
def saved_recommended_model(tmp_backup_path, saved_trained_model):
    '''
    Checkpoint: a trained model with 3 recommended experiments (without results) in new-experiments.csv.
    '''
    path, _, _ = saved_trained_model

    # NOTE: this depends on recommend.recommend() (and on train.train(), see saved_trained_model)
    recommend.recommend(n=3, project_path=path, backup_path=tmp_backup_path / "checkpoint-recommend")

    # recommend() only changes the files, so the strategy has to be loaded again
    strategy, strategy_dm = model.load_model(path)
    yield path, strategy_dm, strategy

@pytest.fixture
def tmp_backup_path(tmp_path):
    path = tmp_path / "backup"
    if not os.path.exists(path):
        os.makedirs(path)
    yield path

def keys(strategy):
    return strategy.domain.inputs.get_keys(), strategy.domain.outputs.get_keys()

def add_random_training_data(strategy, n=20, seed=RAN_SEED):
    '''
    Adds n random experiments, which respect the constraints of the domain, to the strategy
    without fitting it. The outputs are random numbers as well.
    '''
    in_keys, out_keys = keys(strategy)
    samples = strategy.domain.inputs.sample(n * 10, seed=seed)[in_keys]
    fulfilled = strategy.domain.constraints.is_fulfilled(samples)
    experiments = samples[fulfilled].head(n).reset_index(drop=True)
    assert len(experiments) == n, "not enough samples fulfill the constraints"

    rng = np.random.default_rng(seed)
    for key in out_keys:
        # we just use a random value between 0 and 1000.
        experiments[key] = rng.uniform(0, 1000, size=n)

    strategy.tell(experiments, retrain=False)
    return experiments

def write_existing_new_experiments(strategy, path, n_with_results=2, n_pending=1, seed=RAN_SEED):
    in_keys, out_keys = keys(strategy)
    df = strategy.domain.inputs.sample(n_with_results + n_pending, seed=seed)[in_keys]
    for key in out_keys:
        df[key] = [100.0 + i for i in range(n_with_results)] + [pd.NA] * n_pending
    model.write_df(df, path / "new-experiments.csv", file_type=model.DfSaveType.CSV)
    return df.iloc[:n_with_results].reset_index(drop=True)

def read_new_experiments(path):
    return model.read_df(path / "new-experiments.csv", file_type=model.DfSaveType.CSV)

def add_random_results(path, seed=RAN_SEED):
    '''
    Fills in random results for all experiments in new-experiments.csv.
    '''
    df = read_new_experiments(path)
    _, strategy_dm = model.load_model(path)
    rng = np.random.default_rng(seed)
    for key in strategy_dm.domain.outputs.get_keys():
        df[key] = rng.uniform(0, 1000, size=len(df))
    model.write_df(df, path / "new-experiments.csv", file_type=model.DfSaveType.CSV)
    return df

def _assert_frames_equal(a, b, name):
    if a is None or b is None:
        assert a is None and b is None, f"{name}: only one strategy has data"
        return
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, obj=name)

def compare_strategies(strategy_dm1, strategy_1, strategy_dm2, strategy_2, prediction_amount=50, seed=RAN_SEED):
    # validate single components
    assert strategy_dm1.model_dump_json() == strategy_dm2.model_dump_json(), "specs differ"
    _assert_frames_equal(strategy_1.experiments, strategy_2.experiments, "experiments")
    _assert_frames_equal(strategy_1.candidates, strategy_2.candidates, "candidates")
    assert strategy_1.is_fitted == strategy_2.is_fitted, "only one strategy is fitted"

    # use one of the strategies to create a number of inputs to compare predictions.
    if(strategy_1.is_fitted == True):
        X = strategy_1.domain.inputs.sample(prediction_amount, seed=seed)
        assert np.allclose(strategy_1.predict(X).to_numpy(),
                           strategy_2.predict(X).to_numpy())