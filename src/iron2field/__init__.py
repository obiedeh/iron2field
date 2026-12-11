"""iron2field: learned control for heavy equipment, judged by transfer, not by score.

Public API::

    import iron2field
    env = iron2field.make("ExcavatorDig-v0", num_envs=64)
    obs, info = env.reset(seed=0)
"""

from iron2field.envs import DigEnvConfig, ExcavatorDigEnv
from iron2field.registry import make, register, registered
from iron2field.tasks import ACT_DIM, OBS_DIM

__version__ = "0.1.0.dev0"

__all__ = [
    "ACT_DIM",
    "OBS_DIM",
    "DigEnvConfig",
    "ExcavatorDigEnv",
    "__version__",
    "make",
    "register",
    "registered",
]
