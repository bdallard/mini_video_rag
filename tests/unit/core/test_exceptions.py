"""Simple tests for custom exception hierarchy."""

import pytest

from mini_videorag.core.exceptions import (
    ProcessorError,
    VideoLoadError,
    ModelInitError,
)


@pytest.mark.unit
def test_exception_hierarchy():
    """Test that all custom exceptions inherit from ProcessorError."""
    from mini_videorag.core.exceptions import InsufficientDataError, ProcessingError

    assert issubclass(VideoLoadError, ProcessorError)
    assert issubclass(ModelInitError, ProcessorError)
    assert issubclass(InsufficientDataError, ProcessorError)
    assert issubclass(ProcessingError, ProcessorError)


@pytest.mark.unit
def test_catch_specific_exception():
    """Test that specific exceptions can be caught separately."""

    def raise_video_load_error():
        raise VideoLoadError("Test error")

    # Should catch VideoLoadError specifically
    with pytest.raises(VideoLoadError):
        raise_video_load_error()

    # Should also catch as ProcessorError
    with pytest.raises(ProcessorError):
        raise_video_load_error()


@pytest.mark.unit
def test_exception_chaining():
    """Test exception chaining with 'from' clause."""
    try:
        try:
            raise ValueError("Original error")
        except ValueError as e:
            raise ModelInitError("Model init failed") from e
    except ModelInitError as exc:
        assert "Model init failed" in str(exc)
        assert exc.__cause__ is not None
        assert isinstance(exc.__cause__, ValueError)
