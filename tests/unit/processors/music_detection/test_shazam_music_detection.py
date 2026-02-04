"""Minimal tests for Shazam music detection processor."""

import pytest


class TestShazamMusicDetectionProcessor:
    """Test Shazam music detection processor."""

    def test_invalid_video_path(self):
        """Test process with invalid video path."""
        from mini_videorag.processors.music_detection.shazam_music_detection import (
            ShazamMusicDetectionProcessor,
        )

        processor = ShazamMusicDetectionProcessor()
        result = processor.process(video_path="/nonexistent/video.mp4", video_id="test_video")
        assert result.success is False
        assert result.error is not None
