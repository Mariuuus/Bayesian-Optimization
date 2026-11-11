import os
import logging
import shutil
import hashlib
import json

from pathlib import Path
from enum import Enum
from datetime import datetime

class BackupState(Enum):
    PRE_ACTION = 'pre'
    POST_ACTION = 'post'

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

def backup_project(
        action: str, 
        state: BackupState, 
        optional_information: dict = {},
        filesInScope = ['model.json','settings.toml','training-data.csv','new-experiments.csv'],
        ):

    current_datetime = _get_current_datetime_stamp()
    
    # Create Backup-Folder
    curr_time_date_stamp_path = Path(current_datetime)
    base_path: Path = Path(".")
    backup_folder: Path = Path("backup")
    prefix_folder_path : Path = Path(state.value)
    target = base_path / backup_folder / curr_time_date_stamp_path / prefix_folder_path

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
    
    for f in filesInScope:
        project_files_path = "project-data"
        current_file_location = base_path / project_files_path / f
        backup_file_location = target / f

        try:
            shutil.copyfile(current_file_location, backup_file_location)
        except:
            logging.error(f"Not able to copy file {current_file_location} to {backup_file_location}! Escape program.")
            raise RuntimeError("Could not backup all files! (some files might not exist)")

        manifest[f+"_checksum"] = _checksum_for_file(current_file_location)


    # Write manifest file
    _write_json(manifest,target / "manifest.json")


#basic testing
backup_project("TESTRUN", BackupState.PRE_ACTION, optional_information={"WARNING":"This is just a test"})