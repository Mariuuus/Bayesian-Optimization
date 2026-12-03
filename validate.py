from lib import *

logging.info("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
logging.info("Validating that the project files/data and backups are correct:")
logging.info("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
logging.info("> Validating backups...")

backup_folders = list(set([f for f in listdir(get_backup_folder_path()) if isdir(join(get_backup_folder_path(), f))]))
for folder in backup_folders:
    sub = list(set([f for f in listdir(get_backup_folder_path() / folder) if isdir(join(get_backup_folder_path() / folder, f))]))
    for prefix in sub:
        backup_folder_report(folder, BackupState(prefix))