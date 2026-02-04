"""Minimal tests for Hugging Face brand detection processor."""

import pytest
import tempfile
import os


class TestHFBrandDetectionProcessor:
    """Test Hugging Face brand detection processor."""

    def test_invalid_video_path(self):
        """Test process with invalid video path - should raise exception."""
        from mini_videorag.processors.brand_detection.hf_brand_detection import (
            HFBrandDetectionProcessor,
        )

        processor = HFBrandDetectionProcessor()

        # validate_input raises FileNotFoundError, not returning ProcessorResult
        with pytest.raises(FileNotFoundError):
            processor.process(video_path="/nonexistent/video.mp4", video_id="test_video")

    def test_missing_frames_dir(self):
        """Test process with missing frames_dir."""
        from mini_videorag.processors.brand_detection.hf_brand_detection import (
            HFBrandDetectionProcessor,
        )

        processor = HFBrandDetectionProcessor()

        # Create temp video file to pass validation
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            video_path = f.name

        try:
            result = processor.process(video_path=video_path, video_id="test_123")
            assert result.success is False
            assert "frames_dir not provided" in result.error
        finally:
            os.unlink(video_path)

    def test_nonexistent_frames_dir(self):
        """Test process with nonexistent frames_dir."""
        from mini_videorag.processors.brand_detection.hf_brand_detection import (
            HFBrandDetectionProcessor,
        )

        processor = HFBrandDetectionProcessor()

        # Create temp video file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            video_path = f.name

        try:
            result = processor.process(
                video_path=video_path,
                video_id="test_123",
                frames_dir="/nonexistent/frames",
            )
            assert result.success is False
            assert "doesn't exist" in result.error
        finally:
            os.unlink(video_path)
