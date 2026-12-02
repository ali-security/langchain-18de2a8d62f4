"""Test the functionality of loading from langchain-hub."""

from unittest.mock import Mock

import pytest

from langchain_core.utils.loading import try_load_from_hub


def test_path_traversal1() -> None:
    """Test that a path traversal attack is prevented."""
    path = "lc://chains/../../../../../../../../../it.json"
    loader = Mock()

    with pytest.raises(ValueError):
        try_load_from_hub(path, loader, "chains", {"json"})


def test_path_traversal2() -> None:
    """Test that a path traversal attack is prevented."""
    path = "lc@ANYTHING/../../../../../../../../..://chains/it.json"
    loader = Mock()

    with pytest.raises(ValueError):
        try_load_from_hub(path, loader, "chains", {"json"})
