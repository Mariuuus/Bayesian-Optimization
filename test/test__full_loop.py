from test.lib import *
import submit as sub

def test__full_loop(saved_recommended_model, tmp_backup_path):
    proj_path, _, strategy = saved_recommended_model
    results = add_random_results(proj_path)

    sub.submit(project_path=proj_path, backup_path=tmp_backup_path / "submit")
    train.train(project_path=proj_path, backup_path=tmp_backup_path / "train")
    recommend.recommend(n=5, project_path=proj_path, backup_path=tmp_backup_path / "recommend")

    loaded_strategy, _ = model.load_model(proj_path)
    assert loaded_strategy.is_fitted
    assert len(loaded_strategy.experiments) == len(strategy.experiments) + len(results)
    assert len(read_new_experiments(proj_path)) == 5
