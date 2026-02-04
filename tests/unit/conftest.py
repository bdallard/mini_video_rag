"""Unit test fixtures - fast, isolated tests with mocked dependencies."""

import pytest
from unittest.mock import Mock
from mini_videorag.core.pipeline import ProcessorPipeline, PipelineResult
from mini_videorag.core.processor import ProcessorResult


@pytest.fixture
def mock_pipeline_factory():
    """Factory to create mock pipelines with customizable results."""

    def _create_mock_pipeline(processors=None, failures=None):
        """
        Create a mock pipeline with customizable processor results.

        Args:
            processors: Dict of processor results (default: transcription + ocr)
            failures: List of processor names that should fail
        """
        pipeline = Mock(spec=ProcessorPipeline)
        pipeline.output_manager = None

        # Default processors if none specified
        if processors is None:
            processors = {
                "transcription": {"text": "Test transcription"},
                "ocr": {"texts": ["Test OCR"]},
            }

        failures = failures or []

        # Build results
        results = {}
        for proc_name, data in processors.items():
            success = proc_name not in failures
            results[proc_name] = ProcessorResult(
                processor_name=proc_name,
                video_id="test_video",
                success=success,
                data=data if success else {},
                error=None if success else f"{proc_name} failed",
            )

        mock_result = PipelineResult(video_id="test_video")
        mock_result.results = results
        pipeline.run_all = Mock(return_value=mock_result)

        return pipeline

    return _create_mock_pipeline


@pytest.fixture
def mock_pipeline(mock_pipeline_factory):
    """Create a standard mock ProcessorPipeline (backward compatible)."""
    return mock_pipeline_factory()
