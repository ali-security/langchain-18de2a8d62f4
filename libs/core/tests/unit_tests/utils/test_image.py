import pytest

from langchain_core.utils import image as image_utils


@pytest.mark.parametrize("name", ["encode_image", "image_to_data_url"])
def test_image_utils_removed(name: str) -> None:
    """Test that the utilities reading local image files have been removed."""
    with pytest.raises(ValueError, match="removed for security reasons"):
        getattr(image_utils, name)


def test_image_utils_import_removed() -> None:
    """Test that the utilities reading local image files cannot be imported."""
    with pytest.raises(ValueError, match="removed for security reasons"):
        from langchain_core.utils.image import image_to_data_url  # noqa: F401
    with pytest.raises(ValueError, match="removed for security reasons"):
        from langchain_core.utils.image import encode_image  # noqa: F401


def test_image_utils_unknown_attribute() -> None:
    """Test that other missing attributes still raise AttributeError."""
    assert not hasattr(image_utils, "does_not_exist")
    with pytest.raises(AttributeError):
        getattr(image_utils, "does_not_exist")
