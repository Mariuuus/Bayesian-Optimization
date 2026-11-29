from lib import *;

from bofire.data_models.features.api import (ContinuousInput,DiscreteInput)
from bofire.data_models.features.api import ContinuousOutput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.enum import SamplingMethodEnum
from bofire.data_models.domain.api import Inputs, Outputs
from bofire.data_models.constraints.api import (LinearEqualityConstraint)
from bofire.data_models.domain.api import Domain
from bofire.data_models.acquisition_functions.api import qLogNEI
from bofire.data_models.strategies.api import SoboStrategy as SoboStrategyDM
import bofire.surrogates.api as surrogates
from bofire.data_models.surrogates.api import SingleTaskGPSurrogate
import bofire.strategies.api as strategies
from bofire.data_models.strategies.api import AnyStrategy
from bofire.surrogates.botorch_surrogates import BotorchSurrogates
from pydantic import TypeAdapter
import pandas as pd
import numpy as np

def write_df(df, path: Path):
    path.write_text(df.to_json(orient="table", index=False))


def read_df(path: Path) -> pd.DataFrame:
    return pd.read_json(path, orient="table")

def generate_strategy(): 
    # input space
    x1 = ContinuousInput(key="concentration_nutrition", bounds=[100, 500])
    x2 = DiscreteInput(key="temperature", values=[x+20 for x in range(50)], unit="°C")

    # TODO: add linear/other types of constrains: currently unused
    # such as: 
    constr1 = LinearEqualityConstraint(
        features=["x1", "x2", "xn..."], # Ill have to use the names here (such as temperature, )
        coefficients=[1, 1, 1],
        rhs=1,
        # this equals x1 + x2 + x3 = 1
    )

    # objectives
    objective1 = MaximizeObjective(bounds=[0, 1000])
    y1 = ContinuousOutput(key="antibody_count", objective=objective1)

    # input and output collection
    input_features = Inputs(features=[x1, x2])
    output_features = Outputs(features=[y1])

    domain = Domain(inputs=input_features, outputs=output_features,) ##constraints=constraints)

    strategy_data_model = SoboStrategyDM(
        domain=domain,
        acquisition_function=qLogNEI(),
    )
    strategy = strategies.map(strategy_data_model)
    return strategy_data_model, strategy

def load_model(folder=get_project_folder_path()):
    '''
    Will read current model from json within the ´project-data´ folder.
    Only reads the model, no writing. 
    This will load the model, the 
    '''
    strategy_dm = TypeAdapter(AnyStrategy).validate_json(
        (folder / "strategy.json").read_text()
    )
    strategy = strategies.map(strategy_dm)

    if (folder / "training-data.json").exists():
        experiments = read_df(folder / "training-data.json")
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

    if (folder / "new-experiments.json").exists():
        strategy.set_candidates(read_df(folder / "new-experiments.json"))

    return strategy, strategy_dm


def save_model(strategy_dm, strategy, folder=get_project_folder_path()):
    '''
    This will override the the current model within the project data with the given model
    '''
    tmp = {}

    tmp["strategy.json"] = strategy_dm.model_dump_json()

    if strategy.experiments is not None:
        write_df(strategy.experiments, folder / "training-data.json.tmp")

    if strategy.candidates is not None:
            write_df(strategy.candidates, folder / "new-experiments.json.tmp")
    else:
        (folder / "new-experiments.json").unlink(missing_ok=True)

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
        from bofire.data_models.strategies.api import RandomStrategy
        initial = strategies.map(RandomStrategy(domain=strategy_dm.domain, seed=0)).ask(6)
        strategy.add_candidates(initial)
        save_model(strategy_dm, strategy)
    else: 
        logging.info(f"stopping program")