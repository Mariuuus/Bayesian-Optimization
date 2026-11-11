from lib import *

# Step 1: Backup data (pre)
backup_project(
    action="recommend-experiments",
    state=BackupState.PRE_ACTION,
)

# Step 2: Read model and new experiments
#TODO

# Step 3: Recommend n-sized batch
#TODO

# Step 4: Duplicate Check
#TODO: Think of logic on how to handle duplicates if they occur here

# Step 5: Append experiments to new-experiment file

# Step 5: Backup data (post)
backup_project(
    action="recommend-experiments",
    state=BackupState.POST_ACTION,
)