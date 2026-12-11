"""Learners: PPO and SAC on batched tensor environments, and the run harness.

``ppo`` and ``sac`` hold one algorithm each, with settings that default to
the comparison protocol; ``runner`` trains, checkpoints, evaluates and
builds the run record. Both learners treat the end of an episode as the end
of the return and keep their observation statistics in the checkpoint.
"""

from iron2field.algos.common import DeterministicPolicy, RunningNorm
from iron2field.algos.ppo import PPOAgent, PPOSettings
from iron2field.algos.sac import SACAgent, SACSettings

__all__ = ["DeterministicPolicy", "PPOAgent", "PPOSettings", "RunningNorm", "SACAgent",
           "SACSettings"]
