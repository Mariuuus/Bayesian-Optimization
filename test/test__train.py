from test.lib import *
import train

def test__train_fits_model_and_predicts_training_data(tmp_proj_path, tmp_backup_path, setup_strategy):
    strategy_dm, strategy = setup_strategy
    in_keys, out_keys = keys(strategy)
    experiments = add_random_training_data(strategy)
    assert not strategy.is_fitted, "strategy should not be fitted before the training"
    model.save_model(strategy, strategy_dm, tmp_proj_path)
    assert not (tmp_proj_path / "surrogates.json").exists()

    train.train(project_path=tmp_proj_path, backup_path=tmp_backup_path)

    assert (tmp_proj_path / "surrogates.json").exists(), "fitted surrogates should have been saved"
    trained_strategy, _ = model.load_model(tmp_proj_path)
    assert trained_strategy.is_fitted, "strategy should be fitted after the training"
    assert len(trained_strategy.experiments) == len(experiments)

    predictions = trained_strategy.predict(experiments[in_keys])
    for key in out_keys:
        error = (predictions[f"{key}_pred"].to_numpy() - experiments[key].to_numpy())
        tolerance = 0.1 * (experiments[key].max() - experiments[key].min())
        assert np.abs(error).max() < tolerance, f"{key}: prediction does not match (used training data directly)"
