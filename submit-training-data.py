from lib import *

# Step 1: Backup data (pre)
backup_project(
    action="submit-training-data",
    state=BackupState.PRE_ACTION,
)

# Step 2: Read new-experiments and training-data (parse files)
training_data = get_training_data()


# Step 3: Validate new experiments (Format, has at least on row with result and check for duplicate in training data)
#TODO

# Step 4: add completed experiments to training-data and remove from new-experiments
#TODO

# Step 5: Backup data (post)
backup_project(
    action="submit-training-data",
    state=BackupState.POST_ACTION,
)