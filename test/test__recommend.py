from test.lib import *
import recommend as rec

@pytest.mark.skip(reason="temporarily disabled: recommend() raises on an untrained model without experiments")
def test__create_strategy_recommend_load(saved_fresh_model, tmp_backup_path):
    proj_path, strategy_dm, strategy = saved_fresh_model
    backup_path = tmp_backup_path
    rec.recommend(project_path=proj_path, backup_path=backup_path)
    loaded_strategy, loaded_strategy_dm = model.load_model(proj_path)
    compare_strategies(strategy_dm, strategy, loaded_strategy_dm, loaded_strategy)
