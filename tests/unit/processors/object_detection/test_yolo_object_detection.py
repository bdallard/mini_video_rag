"""Minimal tests for YOLO Object Detection processor."""

import pytest


class TestYOLOObjectDetection:
    """Test YOLO Object Detection processor."""

    def test_invalid_video_path(self):
        """Test process with invalid video path - should raise exception."""
        from mini_videorag.processors.object_detection.yolo_object_detection import (
            YOLOObjectDetectionProcessor,
        )

        processor = YOLOObjectDetectionProcessor()

        # validate_input raises FileNotFoundError, not returning ProcessorResult
        with pytest.raises(FileNotFoundError):
            processor.process(
                video_path="/nonexistent/video.mp4", video_id="test_video", num_frames=1
            )
