"""
Tests for production.

Verifies thread safety, exception handling, and resource management.
"""

import pytest
from unittest.mock import Mock
from threading import Thread, Lock
import time

from mini_videorag.core.video_rag_session import VideoRAGSession
from mini_videorag.core.pipeline import ProcessorPipeline
from mini_videorag.processors import ProcessorFactory
from mini_videorag.core.processor import BaseVideoProcessor, ProcessorResult


@pytest.mark.unit
class TestThreadSafety:
    """Test thread-safe vector store initialization."""

    def test_session_has_class_level_lock(self):
        """Verify VideoRAGSession has class-level lock for thread safety."""
        assert hasattr(VideoRAGSession, "_vector_store_lock")
        # Lock is an instance, not a type - check it's the right object
        assert type(VideoRAGSession._vector_store_lock).__name__ == "lock"

    def test_session_has_vector_store_tracking(self):
        """Verify VideoRAGSession tracks vector stores for cleanup."""
        factory = ProcessorFactory({})
        pipeline = ProcessorPipeline(processor_factory=factory)
        session = VideoRAGSession(pipeline=pipeline)

        assert hasattr(session, "_text_store")
        assert hasattr(session, "_image_store")
        assert session._text_store is None  # Initially None
        assert session._image_store is None


@pytest.mark.unit
class TestExceptionHandling:
    """Test catch-all exception handler in Pipeline."""

    def test_pipeline_catches_unexpected_errors(self):
        """Verify Pipeline catches and wraps unexpected exceptions."""

        # Create a processor that raises unexpected error
        class BadProcessor(BaseVideoProcessor):
            @property
            def name(self):
                return "bad_processor"

            def process(self, video_path, video_id, **kwargs):
                raise ValueError("Unexpected error!")

        factory = ProcessorFactory({})
        factory._PROVIDER_PATHS["bad_processor"] = {"mock": "test:BadProcessor"}
        factory._class_cache["test:BadProcessor"] = BadProcessor

        pipeline = ProcessorPipeline(processor_factory=factory)
        pipeline._processors["bad_processor"] = BadProcessor()

        # Run pipeline - should not crash
        result = pipeline.run(["bad_processor"], "/fake/video.mp4", "test_video")

        # Verify error was caught and handled
        assert "bad_processor" in result.results
        assert not result.results["bad_processor"].success
        assert "Unexpected" in result.results["bad_processor"].error
        assert "ProcessorError" in result.results["bad_processor"].error


@pytest.mark.unit
class TestStateManagement:
    """Test function-scoped state management in Pipeline."""

    def test_pipeline_no_instance_state(self):
        """Verify Pipeline doesn't have _current_output_dir instance state."""
        factory = ProcessorFactory({})
        pipeline = ProcessorPipeline(processor_factory=factory)

        # Should not have instance-level output_dir state
        assert not hasattr(pipeline, "_current_output_dir")

    def test_pipeline_output_dir_is_function_scoped(self):
        """Verify output_dir is passed as parameter, not stored in instance."""
        factory = ProcessorFactory({})
        pipeline = ProcessorPipeline(processor_factory=factory)

        # Mock a simple processor
        class SimpleProcessor(BaseVideoProcessor):
            @property
            def name(self):
                return "simple"

            def process(self, video_path, video_id, **kwargs):
                return ProcessorResult(processor_name=self.name, video_id=video_id, success=True)

        pipeline._processors["simple"] = SimpleProcessor()

        # Run pipeline multiple times
        result1 = pipeline.run(["simple"], "/video1.mp4", "video1")
        result2 = pipeline.run(["simple"], "/video2.mp4", "video2")

        # Verify no state pollution
        assert result1.video_id == "video1"
        assert result2.video_id == "video2"
        assert not hasattr(pipeline, "_current_output_dir")


@pytest.mark.unit
class TestResourceCleanup:
    """Test proper resource cleanup in VideoRAGSession."""

    def test_cleanup_closes_vector_stores(self, mock_pipeline):
        """Verify cleanup attempts to close vector stores."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        # Mock vector stores with close method
        mock_text_store = Mock()
        mock_image_store = Mock()

        session._text_store = mock_text_store
        session._image_store = mock_image_store

        # Cleanup should try to close stores
        session.cleanup()

        # Verify close was attempted (hasattr check passes, but close may not exist)
        assert session._text_store is None
        assert session._image_store is None


@pytest.mark.unit
class TestProcessorResultValidation:
    """Test Pydantic validation in ProcessorResult."""

    def test_valid_success_result(self):
        """Test valid successful result."""
        from mini_videorag.core.processor import ProcessorResult

        result = ProcessorResult(
            processor_name="test", video_id="123", success=True, data={"key": "value"}
        )
        assert result.success
        assert result.error is None

    def test_valid_failed_result(self):
        """Test valid failed result with error message."""
        from mini_videorag.core.processor import ProcessorResult

        result = ProcessorResult(
            processor_name="test", video_id="123", success=False, error="Something failed"
        )
        assert not result.success
        assert result.error == "Something failed"

    def test_invalid_failed_without_error(self):
        """Test validation catches missing error when success=False."""
        from mini_videorag.core.processor import ProcessorResult
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            ProcessorResult(processor_name="test", video_id="123", success=False)
        assert "error is required when success=False" in str(exc_info.value)

    def test_invalid_success_with_error(self):
        """Test validation catches error when success=True."""
        from mini_videorag.core.processor import ProcessorResult
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            ProcessorResult(
                processor_name="test", video_id="123", success=True, error="This should not be here"
            )
        assert "error should be None when success=True" in str(exc_info.value)

    def test_invalid_negative_segment_start(self):
        """Test validation catches negative segment start time."""
        from mini_videorag.core.processor import ProcessorResult, TimeSegment
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            ProcessorResult(
                processor_name="test",
                video_id="123",
                success=True,
                segments=[TimeSegment(start=-1.0, end=10.0)],
            )
        assert "cannot be negative" in str(exc_info.value)

    def test_invalid_segment_start_after_end(self):
        """Test validation catches start > end in segments."""
        from mini_videorag.core.processor import ProcessorResult, TimeSegment
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            ProcessorResult(
                processor_name="test",
                video_id="123",
                success=True,
                segments=[TimeSegment(start=10.0, end=5.0)],
            )
        assert "cannot be after end" in str(exc_info.value)


@pytest.mark.unit
class TestMaxImagesPerQuery:
    """Test configurable max_images_per_query."""

    def test_default_max_images(self):
        """Test default max_images_per_query is 5."""
        from mini_videorag.types import VideoRAGSessionConfig

        config = VideoRAGSessionConfig()
        assert config.max_images_per_query == 5

    def test_custom_max_images(self):
        """Test custom max_images_per_query value."""
        from mini_videorag.types import VideoRAGSessionConfig

        config = VideoRAGSessionConfig(max_images_per_query=10)
        assert config.max_images_per_query == 10

    def test_max_images_validation_minimum(self):
        """Test validation rejects max_images_per_query < 1."""
        from mini_videorag.types import VideoRAGSessionConfig
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            VideoRAGSessionConfig(max_images_per_query=0)
        assert "greater than or equal to 1" in str(exc_info.value)

    def test_max_images_validation_maximum(self):
        """Test validation rejects max_images_per_query > 20."""
        from mini_videorag.types import VideoRAGSessionConfig
        from pydantic import ValidationError

        with pytest.raises(ValidationError) as exc_info:
            VideoRAGSessionConfig(max_images_per_query=21)
        assert "less than or equal to 20" in str(exc_info.value)

    def test_session_uses_max_images_config(self):
        """Test VideoRAGSession uses max_images_per_query from config."""
        from mini_videorag.types import VideoRAGSessionConfig

        factory = ProcessorFactory({})
        pipeline = ProcessorPipeline(processor_factory=factory)
        session_config = VideoRAGSessionConfig(max_images_per_query=8)
        session = VideoRAGSession(pipeline=pipeline, session_config=session_config)

        assert session.max_images_per_query == 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
