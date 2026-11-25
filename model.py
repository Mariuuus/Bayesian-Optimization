from lib import *;

from bofire.data_models.features.api import (ContinuousInput,DiscreteInput)
from bofire.data_models.features.api import ContinuousOutput
from bofire.data_models.objectives.api import MaximizeObjective
from bofire.data_models.enum import SamplingMethodEnum
from bofire.data_models.domain.api import Inputs, Outputs
from bofire.data_models.constraints.api import (LinearEqualityConstraint)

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

# main variables
input_features = Inputs(features=[x1, x2])
output_features = Outputs(features=[y1])


'''
Will return input space description via a dataframe and log it as a info print
'''
def describe_input_space():
    description_input_space = input_features.get_reps_df()
    logging.info(description_input_space)
    return description_input_space


'''
sample experiments from the input_features 
does not use the model, but just samples equally using a sampling method
'''
def sample_experiments(n:int=3, method:SamplingMethodEnum=SamplingMethodEnum.LHS):
    X = input_features.sample(n=n, method=method)
    return X

'''
Will read current model from json within the ´project-data´ folder.
Only reads the model, no writing. 
This will load the model, the 
'''
def load_model():
    pass

'''
This will override the the current model within the project data, with the given model
'''
def save_model():
    pass


describe_input_space()
sample_experiments()