"""Vector environments: batching, seeding, auto-reset and episode statistics."""

from iron2field.envs.excavator_dig import (
    EPISODE_KEYS,
    DigEnvConfig,
    DigEnvConfigV1,
    DigEnvConfigV2,
    DigEnvConfigV3,
    ExcavatorDigEnv,
)

__all__ = ["EPISODE_KEYS", "DigEnvConfig", "DigEnvConfigV1", "DigEnvConfigV2",
           "DigEnvConfigV3",
           "ExcavatorDigEnv"]
