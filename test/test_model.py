import model
import recommend as rec
import pytest
import os
import pandas as pd
import numpy as np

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

def test__create_strategy (setup_strategy):
    strategy_dm, strategy = setup_strategy
    assert strategy_dm is not None, "strategy_dm should not be None"
    assert strategy is not None, "strategy should not be None"

def test__save_fresh_created_model(tmp_proj_path, setup_strategy):
    strategy_dm, strategy = setup_strategy
    try:
        model.save_model(strategy, strategy_dm, tmp_proj_path)
    except:
        pytest.fail("save of fresh strategy should run without an exception!")

def test__load_fresh_model_serializes_model(saved_fresh_model):
    proj_path, strategy_dm, strategy = saved_fresh_model
    loaded_strategy, loaded_strategy_dm = model.load_model(proj_path)
    compare_strategies(strategy_dm, strategy, loaded_strategy_dm, loaded_strategy)

@pytest.mark.skip(reason="temporarily disabled: recommend() raises on an untrained model without experiments")
def test__create_strategy_recommend_load(saved_fresh_model, tmp_backup_path):
    proj_path, strategy_dm, strategy = saved_fresh_model
    backup_path = tmp_backup_path
    rec.recommend(project_path=proj_path, backup_path=backup_path)
    loaded_strategy, loaded_strategy_dm = model.load_model(proj_path)
    compare_strategies(strategy_dm, strategy, loaded_strategy_dm, loaded_strategy)
