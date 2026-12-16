"""Tabletop simulation and the simulator-independent coin scorer.

Only the environment classes need MuJoCo and robosuite.
"""


def __getattr__(name):
    if name in {"CoinReorientConfig", "CoinFlipConfig"}:
        from . import coin_task
        return getattr(coin_task, name)
    if name == "CoinReorientEnv":
        from .coin_reorient import CoinReorientEnv
        return CoinReorientEnv
    if name == "CoinFlipEnv":
        from .coin_flip import CoinFlipEnv
        return CoinFlipEnv
    if name == "ResetError":
        from .pick_place import ResetError
        return ResetError
    raise AttributeError(name)
