from lib import *
from model import *

# Step 1: Backup data (pre)
backup_project(
    action="train-model",
    state=BackupState.PRE_ACTION,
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
)