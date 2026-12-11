from test.lib import *
import validate as val

def test__validate_intact_backup(saved_fresh_model, tmp_backup_path, caplog):
    proj_path, _, _ = saved_fresh_model
    model.backup_project(action="test", state=model.BackupState.PRE_ACTION, project_path=proj_path, backup_path=tmp_backup_path)

    with caplog.at_level(logging.INFO):
        val.validate(project_path=proj_path, backup_path=tmp_backup_path)

    assert "`strategy.json`: checksum: matches!" in caplog.text
    assert "does not match!" not in caplog.text


def test__validate_changed_backup(saved_fresh_model, tmp_backup_path, caplog):
    proj_path, _, _ = saved_fresh_model
    model.backup_project(action="test", state=model.BackupState.PRE_ACTION, project_path=proj_path, backup_path=tmp_backup_path)
    backup_file = next(tmp_backup_path.glob("*/pre/strategy.json"))
    backup_file.write_text("changed")

    with caplog.at_level(logging.INFO):
        val.validate(project_path=proj_path, backup_path=tmp_backup_path)

    assert "`strategy.json`: checksum: does not match!" in caplog.text
