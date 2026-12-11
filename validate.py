from lib import *

from os.path import isdir, join

def validate(project_path=get_project_folder_path(), 
             backup_path=get_backup_folder_path()
             ):

    logging.info("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    logging.info("Validating that the project files/data and backups are correct:")
    logging.info("+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++")
    logging.info("> Validating backups...")

    backup_folders = list(set([f for f in listdir(backup_path) if isdir(join(backup_path, f))]))
    for folder in backup_folders:
        sub = list(set([f for f in listdir(backup_path / folder) if isdir(join(backup_path / folder, f))]))
        for prefix in sub:
            backup_folder_report(folder, BackupState(prefix), backup_path)


if (__name__ == "__main__"):
    validate()