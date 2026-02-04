"""Tests for ProcessorPipeline core functionality."""

import pytest
from unittest.mock import Mock, patch
from mini_videorag.core.pipeline import ProcessorPipeline, PipelineResult
from mini_videorag.core.processor import ProcessorResult
from mini_videorag.core.exceptions import (
    VideoLoadError,
    ModelInitError,
    InsufficientDataError,
    ProcessingError,
    ProcessorError,
)


class TestPipelineResult:
    """Test PipelineResult dataclass."""

    def test_initialization(self):
        """Test PipelineResult initialization."""
        result = PipelineResult(video_id="test_video")
        assert result.video_id == "test_video"
        assert result.results == {}

    def test_getitem(self):
        """Test dictionary-style access."""
        proc_result = ProcessorResult(
            processor_name="ocr",
            video_id="test_video",
            success=True,
            data={"text": "test"},
        )
        result = PipelineResult(video_id="test_video", results={"ocr": proc_result})
        assert result["ocr"] == proc_result

    def test_successful_filters_success(self):
        """Test successful() returns only successful results."""
        success_result = ProcessorResult(
            processor_name="ocr",
            video_id="test_video",
            success=True,
            data={"text": "test"},
        )
        failed_result = ProcessorResult(
            processor_name="transcription",
            video_id="test_video",
            success=False,
            error="Failed",
        )
        result = PipelineResult(
            video_id="test_video",
            results={"ocr": success_result, "transcription": failed_result},
        )
        successful = result.successful()
        assert len(successful) == 1
        assert "ocr" in successful
        assert "transcription" not in successful

    def test_failed_filters_failures(self):
        """Test failed() returns only failed results."""
        success_result = ProcessorResult(
            processor_name="ocr",
            video_id="test_video",
            success=True,
            data={"text": "test"},
        )
        failed_result = ProcessorResult(
            processor_name="transcription",
            video_id="test_video",
            success=False,
            error="Failed",
        )
        result = PipelineResult(
            video_id="test_video",
            results={"ocr": success_result, "transcription": failed_result},
        )
        failed = result.failed()
        assert len(failed) == 1
        assert "transcription" in failed
        assert "ocr" not in failed

    def test_repr(self):
        """Test PipelineResult __repr__."""
        result = PipelineResult(video_id="test_video")
        repr_str = repr(result)
        assert "PipelineResult" in repr_str
        assert "test_video" in repr_str


class TestProcessorPipelineInitialization:
    """Test ProcessorPipeline initialization."""

    def test_initialization_with_factory(self):
        """Test pipeline initialization with factory."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)
        assert pipeline.processor_factory == factory
        assert pipeline.workflow == {}  # Empty dict by default
        assert pipeline.output_manager is None

    def test_initialization_with_workflow(self):
        """Test pipeline initialization with workflow."""
        from mini_videorag.processors import ProcessorFactory
        from mini_videorag.types import WorkflowStepConfig

        factory = ProcessorFactory()
        workflow = {
            "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)
        assert pipeline.workflow == workflow

    def test_initialization_without_factory_creates_default(self):
        """Test pipeline initialization without factory creates default factory."""
        pipeline = ProcessorPipeline(processor_factory=None)
        # Should create a default factory
        assert pipeline.processor_factory is not None


class TestProcessorPipelineErrorHandling:
    """Test ProcessorPipeline error handling."""

    def test_handle_processor_error_video_load_error(self):
        """Test error handling for VideoLoadError."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        error = VideoLoadError("File not found")
        result = pipeline._handle_processor_error(error, "ocr", "test_video", "test_video.mp4")

        assert result.success is False
        assert result.processor_name == "ocr"
        assert result.video_id == "test_video"
        assert "VideoLoadError" in result.error

    def test_handle_processor_error_model_init_error(self):
        """Test error handling for ModelInitError."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        error = ModelInitError("Model failed to load")
        result = pipeline._handle_processor_error(error, "ocr", "test_video", "test_video.mp4")

        assert result.success is False
        assert "ModelInitError" in result.error

    def test_handle_processor_error_insufficient_data_error(self):
        """Test error handling for InsufficientDataError."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        error = InsufficientDataError("Not enough frames")
        result = pipeline._handle_processor_error(error, "ocr", "test_video", "test_video.mp4")

        assert result.success is False
        assert "InsufficientDataError" in result.error

    def test_handle_processor_error_processing_error(self):
        """Test error handling for ProcessingError."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        error = ProcessingError("Processing failed")
        result = pipeline._handle_processor_error(error, "ocr", "test_video", "test_video.mp4")

        assert result.success is False
        assert "ProcessingError" in result.error

    def test_handle_processor_error_generic_processor_error(self):
        """Test error handling for generic ProcessorError."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        error = ProcessorError("Generic error")
        result = pipeline._handle_processor_error(error, "ocr", "test_video", "test_video.mp4")

        assert result.success is False
        assert "ProcessorError" in result.error

    def test_handle_processor_error_unexpected_exception(self):
        """Test error handling for unexpected exceptions."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        error = ValueError("Unexpected error")
        result = pipeline._handle_processor_error(error, "ocr", "test_video", "test_video.mp4")

        assert result.success is False
        assert "unexpected error" in result.error.lower()


class TestProcessorPipelineRun:
    """Test ProcessorPipeline run methods."""

    def test_run_single_processor_success(self):
        """Test running a single processor successfully."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        # Mock the processor
        mock_processor = Mock()
        mock_processor.process.return_value = ProcessorResult(
            processor_name="ocr",
            video_id="test_video",
            success=True,
            data={"text": "test"},
        )

        with patch.object(factory, "create", return_value=mock_processor):
            results = pipeline.run(["ocr"], "test.mp4", "test_video")
            assert "ocr" in results.results
            assert results.results["ocr"].success is True

    def test_run_multiple_processors(self):
        """Test running multiple processors."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        # Mock processors
        mock_ocr = Mock()
        mock_ocr.process.return_value = ProcessorResult(
            processor_name="ocr",
            video_id="test_video",
            success=True,
            data={"text": "test"},
        )

        mock_transcription = Mock()
        mock_transcription.process.return_value = ProcessorResult(
            processor_name="transcription",
            video_id="test_video",
            success=True,
            data={"text": "audio"},
        )

        def create_mock(processor_type, **kwargs):
            if processor_type == "ocr":
                return mock_ocr
            return mock_transcription

        with patch.object(factory, "create", side_effect=create_mock):
            results = pipeline.run(["ocr", "transcription"], "test.mp4", "test_video")
            assert "ocr" in results.results
            assert "transcription" in results.results
            assert results.results["ocr"].success is True
            assert results.results["transcription"].success is True

    def test_run_handles_processor_exception(self):
        """Test that run() handles processor exceptions gracefully."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        pipeline = ProcessorPipeline(processor_factory=factory)

        # Mock processor that raises exception
        mock_processor = Mock()
        mock_processor.process.side_effect = VideoLoadError("File not found")

        with patch.object(factory, "create", return_value=mock_processor):
            results = pipeline.run(["ocr"], "test.mp4", "test_video")
            assert "ocr" in results.results
            assert results.results["ocr"].success is False
            assert "VideoLoadError" in results.results["ocr"].error


class TestProcessorPipelineOutputManager:
    """Test ProcessorPipeline output manager integration."""

    def test_output_manager_attached(self):
        """Test that output manager can be attached to pipeline."""
        from mini_videorag.processors import ProcessorFactory
        from mini_videorag.utils.output_manager import OutputManager

        factory = ProcessorFactory()
        config = {"outputs": {"enabled": True, "base_dir": "outputs"}}
        output_manager = OutputManager(config=config)
        pipeline = ProcessorPipeline(processor_factory=factory, output_manager=output_manager)

        assert pipeline.output_manager == output_manager
