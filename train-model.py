from lib import *

# Step 1: Backup data (pre)
backup_project(
    action="train-model",
    state=BackupState.PRE_ACTION,
)

# Step 2: Read model, training-data and settings
#TODO

# Step 3: Fit Surrogate
#TODO

# Step 4: Serialize Model (replace model.json)
#TODO

# Step 5: Backup data (post)
backup_project(
    action="train-model",
    state=BackupState.POST_ACTION,
)