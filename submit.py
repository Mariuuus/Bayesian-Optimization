from lib import *
from model import *

def submit(project_path=get_project_folder_path(), 
           backup_path=get_backup_folder_path()
           ):

    # Step 1: Backup data (pre)
    backup_project(
        action="submit-training-data",
        state=BackupState.PRE_ACTION,
        project_path=project_path,
        backup_path=backup_path
    )

    if (get_project_folder_path() / "new-experiments.csv").exists():
        # Load model
        strategy, strategy_dm = load_model()

        # Step 2: Read new-experiments and training-data (parse files)
        new_res = read_df(get_project_folder_path() / "new-experiments.csv", DfSaveType.CSV)

        # Step 3: Validate new experiments (Format, has at least on row with result and check for duplicate in training data)
        add_new_experiments(strategy, new_res)

        # Step 4: add completed experiments to training-data and remove from new-experiments
        save_model(strategy, strategy_dm)

        # Step 5: Backup data (post)
        backup_project(
            action="submit-training-data",
            state=BackupState.POST_ACTION,
            project_path=project_path,
            backup_path=backup_path
        )
    else: 
        logging.error("There is no new-experiments.csv file!")

if(__name__ == "__main__"):
    submit()