"""Public API: version, registry and package typing marker."""

from importlib import resources

import pytest

import iron2field


def test_version_is_set() -> None:
    """The version string is present so run records can cite it."""
    assert iron2field.__version__


def test_make_builds_registered_task() -> None:
    """make() returns a batched environment with config overrides applied."""
    env = iron2field.make("ExcavatorDig-v0", num_envs=3, episode_seconds=5.0)
    assert env.num_envs == 3
    assert env.max_steps == 100
    assert "ExcavatorDig-v0" in iron2field.registered()


def test_unknown_task_and_duplicate_registration_fail() -> None:
    """Unknown ids raise with the registered list; ids cannot be overwritten."""
    with pytest.raises(KeyError, match="ExcavatorDig-v0"):
        iron2field.make("Nope-v0")
    with pytest.raises(ValueError):
        iron2field.register("ExcavatorDig-v0", lambda **_: None)  # type: ignore[arg-type,return-value]


def test_package_ships_typing_marker() -> None:
    """py.typed is present so downstream type checkers use the annotations."""
    assert resources.files("iron2field").joinpath("py.typed").is_file()
