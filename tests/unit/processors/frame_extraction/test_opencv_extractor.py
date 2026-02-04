"""Minimal tests for OpenCV frame extraction processor."""

import pytest
import tempfile
import os


class TestOpenCVFrameExtractor:
    """Test OpenCV frame extraction processor."""

    def test_invalid_video_path(self):
        """Test process with invalid video path."""
        from mini_videorag.processors.frame_extraction.opencv_extractor import (
            OpenCVFrameExtractor,
        )

        processor = OpenCVFrameExtractor()

        # Create temp frames dir
        with tempfile.TemporaryDirectory() as frames_dir:
            result = processor.process(
                video_path="/nonexistent/video.mp4",
                video_id="test_video",
                frames_dir=frames_dir,
            )
            assert result.success is False
            assert result.error is not None

    def test_missing_frames_dir(self):
        """Test process with missing frames_dir."""
        from mini_videorag.processors.frame_extraction.opencv_extractor import (
            OpenCVFrameExtractor,
        )

        processor = OpenCVFrameExtractor()

        # Create temp video file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            video_path = f.name

        try:
            result = processor.process(video_path=video_path, video_id="test_123")
            assert result.success is False
            assert "frames_dir is required" in result.error
        finally:
            os.unlink(video_path)
