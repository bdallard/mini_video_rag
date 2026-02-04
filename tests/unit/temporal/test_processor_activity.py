"""Unit tests for ProcessorActivity."""

import pytest
from unittest.mock import MagicMock, patch
import numpy as np

from mini_videorag.core.processor import ProcessorResult


@pytest.mark.unit
class TestProcessorActivity:
    """Test suite for ProcessorActivity."""

    def test_initialization(self):
        """Test activity initializes with factory."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )

        factory = ProcessorFactory()
        activity = ProcessorActivity(factory)

        assert activity.factory is factory
        assert activity.logger is not None

    def test_serialize_result_basic(self):
        """Test serialization of basic ProcessorResult."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )

        factory = ProcessorFactory()
        activity = ProcessorActivity(factory)

        result = ProcessorResult(
            processor_name="test",
            video_id="video_123",
            success=True,
            metadata={"key": "value", "count": 42},
        )

        serialized = activity._serialize_result(result)

        assert serialized["processor_name"] == "test"
        assert serialized["video_id"] == "video_123"
        assert serialized["success"] is True
        assert serialized["metadata"]["key"] == "value"
        assert serialized["metadata"]["count"] == 42

    def test_sanitize_metadata_removes_numpy(self):
        """Test that numpy arrays are removed from metadata."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )

        factory = ProcessorFactory()
        activity = ProcessorActivity(factory)

        metadata = {
            "valid_key": "value",
            "numpy_array": np.array([1, 2, 3]),
            "nested": {"inner_array": np.array([4, 5, 6]), "inner_valid": "ok"},
        }

        cleaned = activity._sanitize_metadata(metadata)

        assert "valid_key" in cleaned
        assert cleaned["valid_key"] == "value"

        assert "numpy_array" not in cleaned

        assert "nested" in cleaned
        assert "inner_array" not in cleaned["nested"]
        assert cleaned["nested"]["inner_valid"] == "ok"

    def test_sanitize_metadata_handles_lists(self):
        """Test that lists with numpy are cleaned."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )

        factory = ProcessorFactory()
        activity = ProcessorActivity(factory)

        metadata = {
            "list_with_numpy": [1, 2, np.array([3, 4]), "text"],
            "nested_dicts": [{"key": "value"}, {"array": np.array([5, 6])}],
        }

        cleaned = activity._sanitize_metadata(metadata)

        assert cleaned["list_with_numpy"] == [1, 2, "text"]
        assert len(cleaned["nested_dicts"]) == 2
        assert cleaned["nested_dicts"][0]["key"] == "value"
        assert "array" not in cleaned["nested_dicts"][1]

    @patch("mini_videorag.temporal.activities.processor_activity.activity")
    @patch("mini_videorag.utils.path_resolver.resolve_video_path")
    def test_run_calls_processor(self, mock_resolve_path, mock_activity):
        """Test that run() executes processor and returns serialized result."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )

        mock_resolve_path.return_value = "/path/to/video.mp4"

        # mock processor
        mock_processor = MagicMock()
        mock_processor.process.return_value = ProcessorResult(
            processor_name="test",
            video_id="video_123",
            success=True,
            metadata={"result": "ok"},
        )

        # factory that returns mock processor object
        factory = ProcessorFactory()
        with patch.object(factory, "create", return_value=mock_processor):
            activity_obj = ProcessorActivity(factory)

            # Call run
            result = activity_obj.run(
                processor_name="test",
                video_path="/path/to/video.mp4",
                video_id="video_123",
            )

            # Verify path resolver was called
            mock_resolve_path.assert_called_once_with("/path/to/video.mp4")

            # Verify processor.process was called with resolved path
            mock_processor.process.assert_called_once_with("/path/to/video.mp4", "video_123")

            # Verify result is serialized
            assert result["processor_name"] == "test"
            assert result["video_id"] == "video_123"
            assert result["success"] is True
            assert result["metadata"]["result"] == "ok"

            # Verify heartbeats sent (at least start + end, may include background)
            assert mock_activity.heartbeat.call_count >= 2

    @patch("mini_videorag.temporal.activities.processor_activity.activity")
    @patch("mini_videorag.utils.path_resolver.resolve_video_path")
    def test_run_passes_kwargs_to_processor(self, mock_resolve_path, mock_activity):
        """Test that kwargs are passed through to processor.process()."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )

        # Mock path resolver
        mock_resolve_path.return_value = "/path/to/video.mp4"

        # Create mock processor
        mock_processor = MagicMock()
        mock_processor.process.return_value = ProcessorResult(
            processor_name="test",
            video_id="video_123",
            success=True,
        )

        # Create factory that returns mock processor
        factory = ProcessorFactory()
        with patch.object(factory, "create", return_value=mock_processor):
            activity_obj = ProcessorActivity(factory)

            # Call run with processor_kwargs dict
            activity_obj.run(
                processor_name="test",
                video_path="/path/to/video.mp4",
                video_id="video_123",
                processor_kwargs={
                    "frames_dir": "/tmp/frames",
                    "custom_param": "value",
                },
            )

            # Verify kwargs passed to processor (with resolved path)
            mock_processor.process.assert_called_once_with(
                "/path/to/video.mp4",
                "video_123",
                frames_dir="/tmp/frames",
                custom_param="value",
            )


@pytest.mark.integration
class TestProcessorActivityIntegration:
    """Integration tests for ProcessorActivity with real processors."""

    def test_activity_with_frame_extraction(self):
        """Test activity can execute frame_extraction processor."""
        from mini_videorag.processors.factory import ProcessorFactory
        from mini_videorag.temporal.activities.processor_activity import (
            ProcessorActivity,
        )
        import tempfile
        import os

        factory = ProcessorFactory()
        activity = ProcessorActivity(factory)

        # Create temp directory for frames
        with tempfile.TemporaryDirectory() as tmpdir:
            frames_dir = os.path.join(tmpdir, "frames")
            os.makedirs(frames_dir)

            # Note: This would normally be run by Temporal, but we call directly for testing
            with patch("mini_videorag.temporal.activities.processor_activity.activity"):
                # Use test video from config
                test_video = "./demo/data/test_stt.mp4"
                if not os.path.exists(test_video):
                    pytest.skip("Test video not found")

                result = activity.run(
                    processor_name="frame_extraction",
                    video_path=test_video,
                    video_id="test_123",
                    frames_dir=frames_dir,
                    num_frames=2,
                )

                # Verify result structure
                assert result["processor_name"] == "frame_extraction"
                assert result["video_id"] == "test_123"
                assert result["success"] is True
                assert "data" in result
