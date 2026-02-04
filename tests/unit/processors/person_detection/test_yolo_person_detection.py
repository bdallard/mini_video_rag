"""Minimal tests for YOLO Person Detection processor."""

import pytest
from mini_videorag.processors.person_detection.yolo_detection import (
    YOLOPersonDetectionProcessor,
)


class TestYOLOPersonDetection:
    """Test YOLO Person Detection processor."""

    def test_invalid_video_path(self):
        """Test process with invalid video path."""
        processor = YOLOPersonDetectionProcessor()
        result = processor.process(
            video_path="/nonexistent/video.mp4", video_id="test_video", num_frames=1
        )
        assert result.success is False
        assert result.error is not None
