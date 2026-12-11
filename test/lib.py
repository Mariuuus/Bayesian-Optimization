import pandas as pd
import numpy as np
import pytest

import logging
import model
import os


@pytest.fixture
def tmp_proj_path(tmp_path):
    path = tmp_path / "project-data"
    path.mkdir()
    yield path

@pytest.fixture
def strategy_with_candidates():
    strategy_dm, strategy = model.generate_strategy()
    candidates = strategy.domain.inputs.sample(3, seed=1)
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
def tmp_backup_path(tmp_path):
    path = tmp_path / "backup"
    if not os.path.exists(path):
        os.makedirs(path)
    yield path




def keys(strategy):
    return strategy.domain.inputs.get_keys(), strategy.domain.outputs.get_keys()

def write_existing_new_experiments(strategy, path, n_with_results=2, n_pending=1):
    in_keys, out_keys = keys(strategy)
    df = strategy.domain.inputs.sample(n_with_results + n_pending, seed=7)[in_keys]
    for key in out_keys:
        df[key] = [100.0 + i for i in range(n_with_results)] + [pd.NA] * n_pending
    model.write_df(df, path / "new-experiments.csv", file_type=model.DfSaveType.CSV)
    return df.iloc[:n_with_results].reset_index(drop=True)

def read_new_experiments(path):
    return model.read_df(path / "new-experiments.csv", file_type=model.DfSaveType.CSV)

def _assert_frames_equal(a, b, name):
    if a is None or b is None:
        assert a is None and b is None, f"{name}: only one strategy has data"
        return
    pd.testing.assert_frame_equal(a.reset_index(drop=True), b.reset_index(drop=True),
                                  check_dtype=False, check_exact=False, obj=name)

def compare_strategies(strategy_dm1, strategy_1, strategy_dm2, strategy_2, prediction_amount=50):
    # validate single components
    assert strategy_dm1.model_dump_json() == strategy_dm2.model_dump_json(), "specs differ"
    _assert_frames_equal(strategy_1.experiments, strategy_2.experiments, "experiments")
    _assert_frames_equal(strategy_1.candidates, strategy_2.candidates, "candidates")
    assert strategy_1.is_fitted == strategy_2.is_fitted, "only one strategy is fitted"

    # use one of the strategies to create a number of inputs to compare predictions.
    if(strategy_1.is_fitted == True):
        X = strategy_1.domain.inputs.sample(prediction_amount, seed=42)
        assert np.allclose(strategy_1.predict(X).to_numpy(),
                           strategy_2.predict(X).to_numpy())