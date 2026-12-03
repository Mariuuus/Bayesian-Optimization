from lib import *
from model import *

# variables to manipulate:
N = 5

def recommend(n=N, 
              project_path=get_project_folder_path(), 
              backup_path=get_backup_folder_path()
              ):
    # Step 1: Backup data (pre)
    backup_project(
        action="recommend-experiments",
        state=BackupState.PRE_ACTION,
        project_path=project_path,
        backup_path=backup_path
    )

    # Step 2: Read model and new experiments
    strategy, strategy_dm = load_model(project_path)

    if(strategy.has_sufficient_experiments()):

        # Step 3: Recommend n-sized batch
        candidates = strategy.ask(n, add_pending=True)

        # Step 4: Duplicate Check
        #TODO: Think of logic on how to handle duplicates if they occur here

        # Step 5: Append experiments to new-experiment file
        # happens indirectly due to the structure of the serialization of bofire itself
        save_model(strategy, strategy_dm, project_path)

    else:
        logging.error("Model hasn't been trained yet/is missing experimental data. Cannot recommend experiments at the moment.")
        raise Exception("Model hasn't been trained yet/is missing experimental data. Cannot recommend experiments at the moment.")

    # Step 5: Backup data (post)
    backup_project(
        action="recommend-experiments",
        state=BackupState.POST_ACTION,
        project_path=project_path,
        backup_path=backup_path
    )

if(__name__ == "__main__"):
    recommend()