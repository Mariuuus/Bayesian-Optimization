from model import generate_strategy

def test_create_strategy():
    strategy_dm, strategy = generate_strategy()
    assert strategy_dm is not None, "strategy_dm should not be None"
    assert strategy is not None, "strategy should not be None"