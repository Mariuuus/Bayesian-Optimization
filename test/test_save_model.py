import logging

import pandas as pd
import pytest

import model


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


def _keys(strategy):
    return strategy.domain.inputs.get_keys(), strategy.domain.outputs.get_keys()


def _write_existing_new_experiments(strategy, path, n_with_results=2, n_pending=1):
    in_keys, out_keys = _keys(strategy)
    df = strategy.domain.inputs.sample(n_with_results + n_pending, seed=7)[in_keys]
    for key in out_keys:
        df[key] = [100.0 + i for i in range(n_with_results)] + [pd.NA] * n_pending
    model.write_df(df, path / "new-experiments.csv", file_type=model.DfSaveType.CSV)
    return df.iloc[:n_with_results].reset_index(drop=True)


def _read_new_experiments(path):
    return model.read_df(path / "new-experiments.csv", file_type=model.DfSaveType.CSV)


def test__save_model_creates_missing_project_folder(tmp_path, strategy_with_candidates):
    strategy_dm, strategy = strategy_with_candidates
    proj_path = tmp_path / "nested" / "project-data"
    assert not proj_path.exists()

    model.save_model(strategy, strategy_dm, proj_path)

    assert proj_path.is_dir()
    for f in ["strategy.json", "training-data.csv", "new-experiments.csv"]:
        assert (proj_path / f).exists(), f"{f} should have been written"
    loaded_strategy, _ = model.load_model(proj_path)
    assert len(loaded_strategy.candidates) == len(strategy.candidates)


def test__save_model_keeps_existing_results(tmp_proj_path, strategy_with_candidates, caplog):
    strategy_dm, strategy = strategy_with_candidates
    in_keys, out_keys = _keys(strategy)
    with_results = _write_existing_new_experiments(strategy, tmp_proj_path)

    with caplog.at_level(logging.INFO):
        model.save_model(strategy, strategy_dm, tmp_proj_path)

    saved = _read_new_experiments(tmp_proj_path)
    saved_results = saved[saved[out_keys].notna().any(axis=1)].reset_index(drop=True)
    pd.testing.assert_frame_equal(
        saved_results[in_keys + out_keys], with_results, check_dtype=False
    )
    # the new candidates are still written (without results)
    pending = saved[saved[out_keys].isna().all(axis=1)]
    assert len(pending) == len(strategy.candidates)
    assert "will be kept" in caplog.text


def test__save_model_keeps_existing_results_without_candidates(tmp_proj_path, caplog):
    strategy_dm, strategy = model.generate_strategy()
    in_keys, out_keys = _keys(strategy)
    with_results = _write_existing_new_experiments(strategy, tmp_proj_path)

    with caplog.at_level(logging.INFO):
        model.save_model(strategy, strategy_dm, tmp_proj_path)

    assert (tmp_proj_path / "new-experiments.csv").exists()
    saved = _read_new_experiments(tmp_proj_path)
    pd.testing.assert_frame_equal(
        saved[in_keys + out_keys], with_results, check_dtype=False
    )
    assert "will be kept" in caplog.text


def test__save_model_drops_results_already_in_training_data(tmp_proj_path, caplog):
    strategy_dm, strategy = model.generate_strategy()
    _, out_keys = _keys(strategy)
    with_results = _write_existing_new_experiments(strategy, tmp_proj_path, n_pending=0)
    strategy.tell(with_results, retrain=False)

    with caplog.at_level(logging.INFO):
        model.save_model(strategy, strategy_dm, tmp_proj_path)

    assert not (tmp_proj_path / "new-experiments.csv").exists()
    assert "will be kept" not in caplog.text


def test__save_model_without_existing_results_does_not_log(tmp_proj_path, strategy_with_candidates, caplog):
    strategy_dm, strategy = strategy_with_candidates
    _write_existing_new_experiments(strategy, tmp_proj_path, n_with_results=0, n_pending=2)

    with caplog.at_level(logging.INFO):
        model.save_model(strategy, strategy_dm, tmp_proj_path)

    saved = _read_new_experiments(tmp_proj_path)
    assert len(saved) == len(strategy.candidates)
    assert "will be kept" not in caplog.text


def test__add_new_experiments_only_adds_rows_with_results(tmp_proj_path):
    strategy_dm, strategy = model.generate_strategy()
    in_keys, out_keys = _keys(strategy)
    model.save_model(strategy, strategy_dm, tmp_proj_path)
    with_results = _write_existing_new_experiments(strategy, tmp_proj_path, n_with_results=2, n_pending=1)
    new = _read_new_experiments(tmp_proj_path)
    pending_row = new[new[out_keys].isna().all(axis=1)]

    loaded, loaded_dm = model.load_model(tmp_proj_path)
    model.add_new_experiments(loaded, new)

    assert len(loaded.experiments) == len(with_results)
    assert loaded.experiments[out_keys].notna().all().all()

    model.save_model(loaded, loaded_dm, tmp_proj_path)
    training = model.read_df(tmp_proj_path / "training-data.csv", file_type=model.DfSaveType.CSV)
    assert training[out_keys].notna().all().all(), "training data must not contain rows without results"
    saved_new = _read_new_experiments(tmp_proj_path)
    pd.testing.assert_frame_equal(
        saved_new[in_keys].reset_index(drop=True),
        pending_row[in_keys].reset_index(drop=True),
        check_dtype=False,
    )


def test__add_new_experiments_drops_completed_candidates():
    strategy_dm, strategy = model.generate_strategy()
    _, out_keys = _keys(strategy)
    candidates = strategy.domain.inputs.sample(3, seed=3)
    strategy.add_candidates(candidates)

    completed = candidates.iloc[:2].copy()
    for key in out_keys:
        completed[key] = [1.0, 2.0]
    model.add_new_experiments(strategy, completed)

    assert len(strategy.candidates) == 1
    pd.testing.assert_frame_equal(
        strategy.candidates.reset_index(drop=True),
        candidates.iloc[2:].reset_index(drop=True),
        check_dtype=False,
    )


def test__add_new_experiments_resets_candidates_when_all_completed():
    strategy_dm, strategy = model.generate_strategy()
    _, out_keys = _keys(strategy)
    candidates = strategy.domain.inputs.sample(2, seed=4)
    strategy.add_candidates(candidates)

    completed = candidates.copy()
    for key in out_keys:
        completed[key] = [1.0, 2.0]
    model.add_new_experiments(strategy, completed)

    assert strategy.candidates is None
