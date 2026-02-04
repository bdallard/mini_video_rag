"""Tests for audio_utils module."""

import os
from unittest.mock import MagicMock, patch

import pytest


@pytest.mark.unit
class TestVideoToAudio:
    """Test video_to_audio function."""

    def test_video_to_audio_happy_path(self, tmp_path):
        """Test successful audio extraction from video."""
        video_path = str(tmp_path / "test_video.mp4")
        output_path = str(tmp_path / "test_audio.mp3")

        # Create mock video clip
        mock_audio = MagicMock()
        mock_clip = MagicMock()
        mock_clip.audio = mock_audio

        with patch("moviepy.VideoFileClip", return_value=mock_clip) as mock_vfc:
            from mini_videorag.utils.audio_utils import video_to_audio

            video_to_audio(video_path, output_path)

            # Verify VideoFileClip was called with correct path
            mock_vfc.assert_called_once_with(video_path)

            # Verify audio was extracted with correct parameters
            mock_audio.write_audiofile.assert_called_once_with(
                output_path, bitrate="32k", logger=None
            )

    def test_video_to_audio_sets_ffmpeg_env(self, tmp_path, monkeypatch):
        """Test that IMAGEIO_FFMPEG_EXE is set when not present."""
        # Remove env var if it exists
        monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)

        video_path = str(tmp_path / "test_video.mp4")
        output_path = str(tmp_path / "test_audio.mp3")

        mock_audio = MagicMock()
        mock_clip = MagicMock()
        mock_clip.audio = mock_audio

        with patch("moviepy.VideoFileClip", return_value=mock_clip):
            from mini_videorag.utils.audio_utils import video_to_audio

            video_to_audio(video_path, output_path)

            # Verify env var was set
            assert "IMAGEIO_FFMPEG_EXE" in os.environ
            assert os.environ["IMAGEIO_FFMPEG_EXE"] == "ffmpeg"

    def test_video_to_audio_preserves_existing_ffmpeg_env(self, tmp_path, monkeypatch):
        """Test that existing IMAGEIO_FFMPEG_EXE is not overwritten."""
        custom_path = "/custom/ffmpeg"
        monkeypatch.setenv("IMAGEIO_FFMPEG_EXE", custom_path)

        video_path = str(tmp_path / "test_video.mp4")
        output_path = str(tmp_path / "test_audio.mp3")

        mock_audio = MagicMock()
        mock_clip = MagicMock()
        mock_clip.audio = mock_audio

        with patch("moviepy.VideoFileClip", return_value=mock_clip):
            from mini_videorag.utils.audio_utils import video_to_audio

            video_to_audio(video_path, output_path)

            # Verify env var was not changed
            assert os.environ["IMAGEIO_FFMPEG_EXE"] == custom_path
