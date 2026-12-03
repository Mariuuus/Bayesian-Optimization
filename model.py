from lib import *;

from bofire.data_models.features.api import (ContinuousInput,DiscreteInput)
from bofire.data_models.features.api import ContinuousOutput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.enum import SamplingMethodEnum
from bofire.data_models.domain.api import Inputs, Outputs
from bofire.data_models.constraints.api import (LinearInequalityConstraint)
from bofire.data_models.domain.api import Domain
from bofire.data_models.acquisition_functions.api import qLogNEI
from bofire.data_models.strategies.api import SoboStrategy as SoboStrategyDM
import bofire.strategies.api as strategies
from bofire.data_models.strategies.api import AnyStrategy
from bofire.surrogates.botorch_surrogates import BotorchSurrogates
from pydantic import TypeAdapter
import pandas as pd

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

    # TODO: add linear/other types of constrains: currently unused
    # TODO: check if this temperature is actually applied in our case:
    temperatureShouldOnlyShiftDown = LinearInequalityConstraint(
        features=["temperature_shift_from", "temperature_shift_to"],
        coefficients=[1, -1],
        rhs=0,
        # this equals temperature_shift_from - temperature_shift_to <= 0
    )

    # objectives
    objective1 = MaximizeObjective(bounds=[0, 1000])
    # TODO: add unit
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


def save_model(strategy, strategy_dm, folder=get_project_folder_path()):
    '''
    This will override the the current model within the project data with the given model
    '''

    #TODO: validate, that recommended experiments, should not override, existing etc.

    tmp = {}

    tmp["strategy.json"] = strategy_dm.model_dump_json()

    data_file = folder / "training-data.csv"
    if strategy.experiments is not None:
        write_df(strategy.experiments, folder / "training-data.csv.tmp", file_type=DfSaveType.CSV)
    elif not data_file.exists():
        cols = strategy.domain.inputs.get_keys() + strategy.domain.outputs.get_keys()
        write_df(pd.DataFrame(columns=cols), data_file, file_type=DfSaveType.CSV)

    if strategy.candidates is not None:
        candidates = strategy.candidates.copy()
        for key in strategy.domain.outputs.get_keys():
            if key not in candidates.columns:
                candidates[key] = pd.NA 
        write_df(candidates, folder / "new-experiments.csv.tmp", file_type=DfSaveType.CSV)
    else:
        (folder / "new-experiments.csv").unlink(missing_ok=True)

    if strategy.is_fitted:
        tmp["surrogates.json"] = json.dumps([s.dumps() for s in strategy.surrogates.surrogates])
    else:
        (folder / "surrogates.json").unlink(missing_ok=True)

    for name, text in tmp.items():
        (folder / f"{name}.tmp").write_text(text)

    for f in folder.glob("*.tmp"):
        f.replace(folder / f.name[: -len(".tmp")])

def add_new_experiments(strategy, new_experiments: pd.DataFrame):
    strategy.tell(new_experiments, retrain=False)
    #TODO: drop candidates from pending list, they seem to stay there atm.
    return strategy


def fit_model(strategy):
    strategy.fit()
    return strategy

if __name__ == "__main__":
    y = input("Do you want to create the initial model (overrides current model)? (y/yes)")
    if(y.lower() in ["y", "yes"]):
        strategy_dm, strategy = generate_strategy()
        #from bofire.data_models.strategies.api import RandomStrategy
        #initial = strategies.map(RandomStrategy(domain=strategy_dm.domain, seed=0)).ask(6)
        #strategy.add_candidates(initial)
        save_model(strategy_dm, strategy)
    else: 
        logging.info(f"stopping program")