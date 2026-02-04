import pytest
from pydantic import ValidationError

from mini_videorag.types.temporal import (
    WorkflowProgress,
    WorkflowResult,
    TemporalActivityConfig,
    RetryConfig,
    TemporalConfig,
)
from mini_videorag.core.processor import ProcessorResult


@pytest.mark.unit
class TestWorkflowProgress:
    """Test suite for WorkflowProgress type."""

    def test_workflow_progress_basic(self):
        """Test WorkflowProgress initialization and validation."""
        # Valid initialization
        progress = WorkflowProgress(
            total_processors=10,
            completed_processors=5,
            current_processor="ocr",
            progress_pct=50.0,
            completed_processor_names=["transcription", "frame_extraction"],
        )
        assert progress.total_processors == 10
        assert progress.progress_pct == 50.0

        # Validation: negative processors rejected
        with pytest.raises(ValidationError):
            WorkflowProgress(total_processors=-1, completed_processors=0, progress_pct=0.0)

        # Validation: progress_pct > 100 rejected
        with pytest.raises(ValidationError):
            WorkflowProgress(total_processors=10, completed_processors=10, progress_pct=150.0)


@pytest.mark.unit
class TestWorkflowResult:
    """Test suite for WorkflowResult type."""

    def test_workflow_result_with_processors(self):
        """Test WorkflowResult with multiple processor results."""
        result = WorkflowResult(
            video_id="video_123",
            results={
                "transcription": ProcessorResult(
                    processor_name="transcription", video_id="video_123", success=True
                ),
                "ocr": ProcessorResult(
                    processor_name="ocr", video_id="video_123", success=False, error="OCR failed"
                ),
            },
            total_processors=2,
            completed_processors=2,
        )

        assert result.video_id == "video_123"
        assert len(result.results) == 2
        assert result.results["transcription"].success is True
        assert result.results["ocr"].error == "OCR failed"


@pytest.mark.unit
class TestRetryConfig:
    """Test suite for RetryConfig type."""

    def test_retry_config_basic(self):
        """Test RetryConfig defaults and validation."""
        # Defaults
        config = RetryConfig()
        assert config.maximum_attempts == 3
        assert "ModelInitError" in config.non_retryable_errors

        # Custom values
        config = RetryConfig(maximum_attempts=5, non_retryable_errors=["CustomError"])
        assert config.maximum_attempts == 5

        # Validation: rejects zero/negative values
        with pytest.raises(ValidationError):
            RetryConfig(initial_interval_seconds=0)


@pytest.mark.unit
class TestTemporalActivityConfig:
    """Test suite for TemporalActivityConfig type."""

    def test_activity_config_basic(self):
        """Test TemporalActivityConfig defaults and custom values."""
        # Defaults
        config = TemporalActivityConfig()
        assert config.start_to_close_timeout_minutes == 30
        assert isinstance(config.retry, RetryConfig)

        # Custom with overrides
        config = TemporalActivityConfig(
            start_to_close_timeout_minutes=60,
            processor_overrides={"transcription": {"start_to_close_timeout_minutes": 120}},
        )
        assert config.start_to_close_timeout_minutes == 60
        assert "transcription" in config.processor_overrides

        # Validation: rejects zero/negative timeouts
        with pytest.raises(ValidationError):
            TemporalActivityConfig(start_to_close_timeout_minutes=0)


@pytest.mark.unit
class TestTemporalConfig:
    """Test suite for TemporalConfig type."""

    def test_temporal_config_from_dict(self):
        """Test TemporalConfig.from_dict() with nested configuration."""
        config_dict = {
            "activity": {
                "start_to_close_timeout_minutes": 45,
                "retry": {"maximum_attempts": 4},
                "processor_overrides": {"transcription": {"start_to_close_timeout_minutes": 120}},
            },
            "workflow": {"execution_timeout_minutes": 180},
        }

        config = TemporalConfig.from_dict(config_dict)

        assert config.activity.start_to_close_timeout_minutes == 45
        assert config.activity.retry.maximum_attempts == 4
        assert "transcription" in config.activity.processor_overrides
        assert config.workflow["execution_timeout_minutes"] == 180
