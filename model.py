from lib import *;

from bofire.data_models.features.api import (ContinuousInput,DiscreteInput)
from bofire.data_models.features.api import ContinuousOutput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.domain.api import Inputs, Outputs
from bofire.data_models.constraints.api import (LinearInequalityConstraint)
from bofire.data_models.domain.api import Domain
from bofire.data_models.acquisition_functions.api import qLogNEI
from bofire.data_models.strategies.api import SoboStrategy as SoboStrategyDM
from bofire.data_models.strategies.api import AnyStrategy
from bofire.surrogates.botorch_surrogates import BotorchSurrogates
import bofire.strategies.api as strategies

import pandas as pd
from pydantic import TypeAdapter

class DfSaveType(Enum):
    JSON=0
    CSV=1

def write_df(df, path: Path, file_type: DfSaveType = DfSaveType.JSON):
    if(file_type == DfSaveType.JSON):
        path.write_text(df.to_json(orient="table", index=False))
    elif(file_type == DfSaveType.CSV):
        path.write_text(df.to_csv(index=False))


def read_df(path: Path, file_type: DfSaveType = DfSaveType.JSON):
    if(file_type == DfSaveType.JSON):
        return pd.read_json(path, orient="table")
    elif(file_type == DfSaveType.CSV):
        return pd.read_csv(path)
    

def generate_strategy(): 
    # input space
    x1 = ContinuousInput(key="nutrition", bounds=[10, 200], unit="mL/day")
    x2 = ContinuousInput(key="temperature_shift_from", bounds=[20,50], unit="°C")
    x3 = ContinuousInput(key="temperature_shift_to", bounds=[20,50], unit="°C")
    x4 = DiscreteInput(key="temperature_shift_day", values=[x+1 for x in range(14)], unit="day")

    # TODO: check if this temperature is actually applied in our case:
    temperatureShouldOnlyShiftDown = LinearInequalityConstraint(
        features=["temperature_shift_from", "temperature_shift_to"],
        coefficients=[-1, 1],
        rhs=0,
        # this equals temperature_shift_to - temperature_shift_from <= 0
    )

    # objectives
    objective1 = MaximizeObjective(bounds=[0, 1000])
    y1 = ContinuousOutput(key="antibody_titer", objective=objective1, unit="mg/L")

    # input and output collection
    input_features = Inputs(features=[x1, x2, x3, x4])
    output_features = Outputs(features=[y1])

    domain = Domain(
        inputs=input_features, 
        outputs=output_features, 
        constraints=[temperatureShouldOnlyShiftDown]
        )

    strategy_data_model = SoboStrategyDM(
        domain=domain,
        acquisition_function=qLogNEI(),
    )
    strategy = strategies.map(strategy_data_model)
    return strategy_data_model, strategy

def load_model(folder=get_project_folder_path()):
    '''
    Reads the current model from the project-data folder. Only reads, never writes.
    '''
    strategy_dm = TypeAdapter(AnyStrategy).validate_json(
        (folder / "strategy.json").read_text()
    )
    strategy = strategies.map(strategy_dm)
    in_keys = strategy.domain.inputs.get_keys()
    out_keys = strategy.domain.outputs.get_keys()

    data_file = folder / "training-data.csv"
    if data_file.exists():
        experiments = read_df(data_file, file_type=DfSaveType.CSV).dropna(subset=out_keys)
        if not experiments.empty:
            weights_file = folder / "surrogates.json"
            if not weights_file.exists():
                strategy.tell(experiments)
            else:
                strategy.tell(experiments, retrain=False)
                strategy.surrogates = BotorchSurrogates(data_model=strategy.surrogate_specs)
                for s, w in zip(
                    strategy.surrogates.surrogates, json.loads(weights_file.read_text())
                ):
                    s.loads(w)
                    s._is_fitted = True
                strategy.model = strategy.surrogates.compatibilize(
                    inputs=strategy.domain.inputs, outputs=strategy.domain.outputs
                )
                strategy._is_fitted = True
                strategy._tell()

    cand_file = folder / "new-experiments.csv"
    if cand_file.exists():
        df = read_df(cand_file, file_type=DfSaveType.CSV)
        for key in out_keys:
            if key not in df.columns:
                df[key] = pd.NA
        pending = df[df[out_keys].isna().any(axis=1)]
        if not pending.empty:
            strategy.set_candidates(pending[in_keys])

    return strategy, strategy_dm


def _existing_experiment_results(strategy, cand_file: Path, in_keys, out_keys):
    '''
    Returns the rows of an existing new-experiments file that already contain results
    (a value in at least one output column) and are not yet part of the training data.
    Those rows must not be overwritten when the model is saved.
    '''
    if not cand_file.exists():
        return None

    existing = read_df(cand_file, file_type=DfSaveType.CSV)
    for key in out_keys:
        if key not in existing.columns:
            existing[key] = pd.NA

    with_results = existing[existing[out_keys].notna().any(axis=1)][in_keys + out_keys]
    if with_results.empty:
        return None

    # results that have already been submitted (are in the training data) are not kept
    if strategy.experiments is not None and not strategy.experiments.empty:
        keys = in_keys + out_keys
        merged = with_results.merge(
            strategy.experiments[keys].drop_duplicates(), on=keys, how="left", indicator=True
        )
        with_results = merged[merged["_merge"] == "left_only"][keys]
        if with_results.empty:
            return None

    logging.info(
        f"`{cand_file}` contains {len(with_results)} experiment(s) with results "
        f"in {out_keys}, which are not part of the training data yet. Those results will be kept."
    )
    return with_results.reset_index(drop=True)


def save_model(strategy, strategy_dm, folder=get_project_folder_path()):
    '''
    This will override the the current model within the project data with the given model
    '''

    folder = Path(folder)
    if not folder.exists():
        logging.info(f"Project folder `{folder}` does not exist, creating it.")
        folder.mkdir(parents=True)

    in_keys = strategy.domain.inputs.get_keys()
    out_keys = strategy.domain.outputs.get_keys()

    tmp = {}

    tmp["strategy.json"] = strategy_dm.model_dump_json()

    data_file = folder / "training-data.csv"
    if strategy.experiments is not None:
        write_df(strategy.experiments, folder / "training-data.csv.tmp", file_type=DfSaveType.CSV)
    elif not data_file.exists():
        cols = strategy.domain.inputs.get_keys() + strategy.domain.outputs.get_keys()
        write_df(pd.DataFrame(columns=cols), data_file, file_type=DfSaveType.CSV)

    cand_file = folder / "new-experiments.csv"
    results_to_keep = _existing_experiment_results(strategy, cand_file, in_keys, out_keys)

    if strategy.candidates is not None:
        candidates = strategy.candidates.copy()
        for key in out_keys:
            if key not in candidates.columns:
                candidates[key] = pd.NA
        candidates = candidates[in_keys + out_keys]
    else:
        candidates = None

    parts = [df for df in (results_to_keep, candidates) if df is not None and not df.empty]
    if parts:
        new_experiments = pd.concat(parts, ignore_index=True) if len(parts) > 1 else parts[0]
        write_df(new_experiments, folder / "new-experiments.csv.tmp", file_type=DfSaveType.CSV)
    else:
        cand_file.unlink(missing_ok=True)

    if strategy.is_fitted:
        tmp["surrogates.json"] = json.dumps([s.dumps() for s in strategy.surrogates.surrogates])
    else:
        (folder / "surrogates.json").unlink(missing_ok=True)

    for name, text in tmp.items():
        (folder / f"{name}.tmp").write_text(text)

    for f in folder.glob("*.tmp"):
        f.replace(folder / f.name[: -len(".tmp")])

def add_new_experiments(strategy, new_experiments: pd.DataFrame):
    '''
    Adds the experiments that contain results (a value in at least one output column)
    to the training data and removes them from the pending candidates.
    Experiments without results are ignored and stay pending.
    '''
    in_keys = strategy.domain.inputs.get_keys()
    out_keys = strategy.domain.outputs.get_keys()

    new_experiments = new_experiments.copy()
    for key in out_keys:
        if key not in new_experiments.columns:
            new_experiments[key] = pd.NA
    completed = new_experiments[new_experiments[out_keys].notna().any(axis=1)]

    skipped = len(new_experiments) - len(completed)
    if skipped:
        logging.info(f"{skipped} experiment(s) without results are skipped and stay pending.")
    if completed.empty:
        return strategy

    strategy.tell(completed, retrain=False)

    # bofire's tell() does not touch the pending candidates, so drop the completed ones here
    if strategy.candidates is not None:
        merged = strategy.candidates.merge(
            completed[in_keys].drop_duplicates(), on=in_keys, how="left", indicator=True
        )
        still_pending = merged[merged["_merge"] == "left_only"][in_keys]
        if still_pending.empty:
            strategy.reset_candidates()
        else:
            strategy.set_candidates(still_pending.reset_index(drop=True))

    return strategy


def fit_model(strategy):
    strategy.fit()
    return strategy

if __name__ == "__main__":
    y = input("Do you want to create the initial model (overrides current model)? (y/yes)")
    if(y.lower() in ["y", "yes"]):
        strategy_dm, strategy = generate_strategy()
        save_model(strategy, strategy_dm)
    else: 
        logging.info(f"stopping program")