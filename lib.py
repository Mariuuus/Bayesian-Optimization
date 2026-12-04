import logging
import os
import shutil
import hashlib
import json

from pathlib import Path
from enum import Enum
from datetime import datetime

from os import listdir
from os.path import isfile, join
from rich.logging import RichHandler

logging.basicConfig(level="INFO", format="%(message)s", datefmt="[%X]", handlers=[RichHandler(rich_tracebacks=True)])

class BackupState(Enum):
    PRE_ACTION = "pre"
    POST_ACTION = "post"

def _get_current_datetime_stamp() -> str:
    return (datetime.now().strftime("%Y-%m-%d_%H-%M-%S"))

def _checksum_for_file(file_path: Path, chunk_size: int = 65536) -> dict:
    h = hashlib.sha256()
    with open(file_path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)

    size_bytes = file_path.stat().st_size

    return {
        "sha256": h.hexdigest(),
        "size_kb": round(size_bytes / 1024, 2),
    }

def _write_json(data: dict, path: Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")

def backup_folder_report(timestamp: str, state: BackupState):
    curr_time_date_stamp_path: Path = Path(timestamp)
    prefix_folder_path : Path = Path(state.value)
    target_folder = get_backup_folder_path() / curr_time_date_stamp_path / prefix_folder_path

    logging.info(f"## `{target_folder}` ##")

    try: 
        with open(target_folder / Path("manifest.json"), 'r') as f:
            manifest = json.load(f)
        
        logging.debug(f"Manifest:")
        logging.debug(json.dumps(manifest, indent=4))
        
        logging.info(f"1. Validate files (from manifest.json):")
        files = list(set([f for f in listdir(target_folder) if isfile(join(target_folder, f))]) - set(['manifest.json']))

        for file in files:
            checksum_manifest = manifest[file+"_checksum"]
            if(checksum_manifest != None): 
                current_checksum = _checksum_for_file(target_folder / Path(file))
                if(current_checksum==checksum_manifest):
                    logging.info(f"- `{file}`: checksum: matches!")
                else:
                    logging.warning(f"- `{file}`: checksum: does not match!")

            else:
                logging.info(f"Skipping `{file}` due to no checksum in manifest!") 
    except Exception as e:
        logging.warning(f"Could not valide backup! due to: {str(e)}")

def get_backup_folder_path():
    base_path: Path = Path(".")
    backup_folder: Path = Path("backup")

    return base_path / backup_folder

def get_project_folder_path():
    base_path: Path = Path(".")
    project_files_path: Path = Path("project-data")
    
    return base_path / project_files_path

def backup_project(
        action: str, 
        state: BackupState, 
        optional_information: dict = {},
        files_in_scope = ['strategy.json','surrogates.json','training-data.csv','new-experiments.csv'],
        backup_path = get_backup_folder_path(),
        project_path = get_project_folder_path(),
        ):

    current_datetime = _get_current_datetime_stamp()
    # Create Backup-Folder
    curr_time_date_stamp_path = Path(current_datetime)
    prefix_folder_path : Path = Path(state.value)
    target = backup_path / curr_time_date_stamp_path / prefix_folder_path

    try:
        os.makedirs(target, exist_ok=False)
    except FileExistsError:
        logging.error(f"Folder already exists: {target}. Wait and retry!")
        raise RuntimeError("Backup folder exists!")

    manifest = {
        "run_id": f"{current_datetime}_{state.value}_{action}",
        "created_at": current_datetime,
        "state": state.name,
        "action": action,
        **optional_information
        # TODO: code_version and some env-vars such as the seed, n-experiments etc.
    }
    
    for f in files_in_scope:
        current_file_location = project_path / f
        backup_file_location = target / f

        try:
            shutil.copyfile(current_file_location, backup_file_location)
            manifest[f+"_checksum"] = _checksum_for_file(current_file_location)
        except:
            logging.warning(f"Not able to copy file {current_file_location} to {backup_file_location}!")

    # Write manifest file
    _write_json(manifest,target / "manifest.json")


if(__name__ == "__main__"):
    #  basic testing
    #backup_project("TESTRUN", BackupState.PRE_ACTION, optional_information={"WARNING":"This is just a test"})
    backup_folder_report("2026-11-24_13-59-49", BackupState.PRE_ACTION)