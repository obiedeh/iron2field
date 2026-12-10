"""The package imports on a CPU-only machine with no simulator installed."""

import iron2field


def test_version_is_set() -> None:
    """The version string is present so run records can cite it."""
    assert iron2field.__version__ == "0.0.1"
