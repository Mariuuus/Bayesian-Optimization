from lib import *
from model import *

# Step 1: Backup data (pre)
backup_project(
    action="submit-training-data",
    state=BackupState.PRE_ACTION,
)

# Load model
strategy, strategy_dm = load_model()

if (get_project_folder_path() / "new-experiments.json").exists():
    # Step 2: Read new-experiments and training-data (parse files)
    new_res = read_df(get_project_folder_path() / "new-experiments.json")

    # Step 3: Validate new experiments (Format, has at least on row with result and check for duplicate in training data)
    add_new_experiments(strategy, new_res)

    # Step 4: add completed experiments to training-data and remove from new-experiments
    save_model(strategy_dm, strategy)

    # Step 5: Backup data (post)
    backup_project(
        action="submit-training-data",
        state=BackupState.POST_ACTION,
    )
else: 
    logging.error("There is no new-experiments.json file!")
