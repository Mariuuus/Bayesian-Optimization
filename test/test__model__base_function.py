from test.lib import *

def test__create_strategy(setup_strategy):
    strategy_dm, strategy = setup_strategy
    assert strategy_dm is not None, "strategy_dm should not be None"
    assert strategy is not None, "strategy should not be None"


def test__load_fresh_model_serializes_model(saved_fresh_model):
    proj_path, strategy_dm, strategy = saved_fresh_model
    loaded_strategy, loaded_strategy_dm = model.load_model(proj_path)
    compare_strategies(strategy_dm, strategy, loaded_strategy_dm, loaded_strategy)
