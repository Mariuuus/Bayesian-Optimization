from test.lib import *
import submit as sub

def test__submit_adds_results_to_training_data(saved_recommended_model, tmp_backup_path):
    proj_path, _, strategy = saved_recommended_model
    results = add_random_results(proj_path)

    sub.submit(project_path=proj_path, backup_path=tmp_backup_path)

    loaded_strategy, _ = model.load_model(proj_path)
    assert len(loaded_strategy.experiments) == len(strategy.experiments) + len(results)
    assert not (proj_path / "new-experiments.csv").exists(), "all recommendations have been submitted"


# add_new_experiments() from model.py is the main step of submit()

def test__add_new_experiments_only_adds_rows_with_results(tmp_proj_path):
    strategy_dm, strategy = model.generate_strategy()
    in_keys, out_keys = keys(strategy)
    model.save_model(strategy, strategy_dm, tmp_proj_path)
    with_results = write_existing_new_experiments(strategy, tmp_proj_path, n_with_results=2, n_pending=1)
    new = read_new_experiments(tmp_proj_path)
    pending_row = new[new[out_keys].isna().all(axis=1)]

    loaded, loaded_dm = model.load_model(tmp_proj_path)
    model.add_new_experiments(loaded, new)

    assert len(loaded.experiments) == len(with_results)
    assert loaded.experiments[out_keys].notna().all().all()

    model.save_model(loaded, loaded_dm, tmp_proj_path)
    training = model.read_df(tmp_proj_path / "training-data.csv", file_type=model.DfSaveType.CSV)
    assert training[out_keys].notna().all().all(), "training data must not contain rows without results"
    saved_new = read_new_experiments(tmp_proj_path)
    pd.testing.assert_frame_equal(
        saved_new[in_keys].reset_index(drop=True),
        pending_row[in_keys].reset_index(drop=True),
        check_dtype=False,
    )


def test__add_new_experiments_drops_completed_candidates():
    strategy_dm, strategy = model.generate_strategy()
    _, out_keys = keys(strategy)
    candidates = strategy.domain.inputs.sample(3, seed=RAN_SEED)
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
    _, out_keys = keys(strategy)
    candidates = strategy.domain.inputs.sample(2, seed=RAN_SEED)
    strategy.add_candidates(candidates)

    completed = candidates.copy()
    for key in out_keys:
        completed[key] = [1.0, 2.0]
    model.add_new_experiments(strategy, completed)

    assert strategy.candidates is None
