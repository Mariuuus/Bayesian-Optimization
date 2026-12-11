from test.lib import *
import recommend as rec

def test__recommend_adds_new_experiments(saved_trained_model, tmp_backup_path):
    proj_path, _, _ = saved_trained_model

    rec.recommend(n=3, project_path=proj_path, backup_path=tmp_backup_path)

    assert len(read_new_experiments(proj_path)) == 3
