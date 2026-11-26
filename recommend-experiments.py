from lib import *
from model import *

# variables to manipulate:
N = 5


# Step 1: Backup data (pre)
backup_project(
    action="recommend-experiments",
    state=BackupState.PRE_ACTION,
)


# Step 2: Read model and new experiments
strategy, strategy_dm = load_model()

# Step 3: Recommend n-sized batch
candidates = strategy.ask(N, add_pending=True)

# Step 4: Duplicate Check
#TODO: Think of logic on how to handle duplicates if they occur here

# Step 5: Append experiments to new-experiment file
# happens indirectly due to the structure of the serialization of bofire itself
save_model(strategy, strategy_dm)

# Step 5: Backup data (post)
backup_project(
    action="recommend-experiments",
    state=BackupState.POST_ACTION,
)