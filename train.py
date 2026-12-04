from lib import *
from model import *

def train(project_path=get_project_folder_path(), 
          backup_path=get_backup_folder_path()
          ):

    # Step 1: Backup data (pre)
    backup_project(
        action="train-model",
        state=BackupState.PRE_ACTION,
        project_path=project_path,
        backup_path=backup_path
    )

    # Step 2: Read model, training-data and settings
    strategy, strategy_dm = load_model()

    # Step 3: Fit Surrogate
    fit_model(strategy)

    # Step 4: Serialize Model (replace model.json)
    save_model(strategy, strategy_dm)

    # Step 5: Backup data (post)
    backup_project(
        action="train-model",
        state=BackupState.POST_ACTION,
        project_path=project_path,
        backup_path=backup_path
    )


if (__name__ == "__main__"):
    train()