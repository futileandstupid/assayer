"""Verification suite package for assayer."""

import assayer


def test_assayer_package_version_exposed() -> None:
    """Verify the top-level assayer package exposes its canonical release version."""
    assert assayer.__version__ == "0.1.0"
