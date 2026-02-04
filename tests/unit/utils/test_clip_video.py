"""Tests for clip_video module."""

import json
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest


@pytest.mark.unit
class TestVideoToImages:
    """Test video_to_images function."""

    def test_video_to_images_happy_path(self, tmp_path, monkeypatch):
        """Test successful frame extraction from video."""
        video_path = str(tmp_path / "test_video.mp4")
        output_folder = str(tmp_path / "frames")
        num_frames = 3

        # Mock video clip with duration
        mock_clip = MagicMock()
        mock_clip.duration = 10.0  # 10 second video
        mock_clip.fps = 30

        # Create fake frames (numpy arrays)
        fake_frame = np.zeros((480, 640, 3), dtype=np.uint8)

        def mock_get_frame(t):
            return fake_frame

        mock_clip.get_frame = mock_get_frame

        # Mock cv2 operations
        mock_cv2 = MagicMock()
        mock_cv2.COLOR_RGB2BGR = 4  # cv2 constant
        mock_cv2.cvtColor = MagicMock(return_value=fake_frame)
        mock_cv2.putText = MagicMock(return_value=fake_frame)
        mock_cv2.FONT_HERSHEY_SIMPLEX = 1
        mock_cv2.LINE_AA = 16
        mock_cv2.imwrite = MagicMock(return_value=True)

        # Remove env var if exists
        monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)

        with (
            patch("moviepy.VideoFileClip", return_value=mock_clip),
            patch("mini_videorag.utils.clip_video.cv2", mock_cv2),
        ):
            from mini_videorag.utils.clip_video import video_to_images

            video_to_images(video_path, output_folder, num_frames)

            # Verify output folder was created
            assert os.path.exists(output_folder)

            # Verify metadata file was created
            metadata_path = Path(output_folder) / "frames_metadata.json"
            assert metadata_path.exists()

            # Load and verify metadata
            with open(metadata_path, "r") as f:
                metadata = json.load(f)

            assert metadata["duration"] == 10.0
            assert metadata["num_frames"] == num_frames
            assert len(metadata["frames"]) == num_frames

            # Verify frames were extracted at correct timestamps
            # linspace(0, 10, 3, endpoint=False) = [0.0, 3.33..., 6.66...]
            expected_timestamps = [0.0, 3.3333333333333335, 6.666666666666667]
            for i, frame_info in enumerate(metadata["frames"]):
                assert frame_info["frame_index"] == i
                assert abs(frame_info["timestamp"] - expected_timestamps[i]) < 0.01
                assert frame_info["filename"] == f"frame{i:04d}.png"

            # Verify cv2 operations were called
            assert mock_cv2.cvtColor.call_count == num_frames
            assert mock_cv2.putText.call_count == num_frames
            assert mock_cv2.imwrite.call_count == num_frames

    def test_video_to_images_sets_ffmpeg_env(self, tmp_path, monkeypatch):
        """Test that IMAGEIO_FFMPEG_EXE is set when not present."""
        monkeypatch.delenv("IMAGEIO_FFMPEG_EXE", raising=False)

        video_path = str(tmp_path / "test_video.mp4")
        output_folder = str(tmp_path / "frames")

        mock_clip = MagicMock()
        mock_clip.duration = 5.0
        mock_clip.fps = 30
        mock_clip.get_frame = MagicMock(return_value=np.zeros((480, 640, 3), dtype=np.uint8))

        mock_cv2 = MagicMock()
        mock_cv2.COLOR_RGB2BGR = 4
        mock_cv2.cvtColor = MagicMock(return_value=np.zeros((480, 640, 3), dtype=np.uint8))
        mock_cv2.putText = MagicMock(return_value=np.zeros((480, 640, 3), dtype=np.uint8))
        mock_cv2.imwrite = MagicMock(return_value=True)

        with (
            patch("moviepy.VideoFileClip", return_value=mock_clip),
            patch("mini_videorag.utils.clip_video.cv2", mock_cv2),
        ):
            from mini_videorag.utils.clip_video import video_to_images

            video_to_images(video_path, output_folder, num_frames=2)

            # Verify env var was set (uses os.environ.get() which returns "ffmpeg" as default)
            assert "IMAGEIO_FFMPEG_EXE" in os.environ

    def test_video_to_images_creates_output_folder(self, tmp_path):
        """Test that output folder is created if it doesn't exist."""
        video_path = str(tmp_path / "test_video.mp4")
        output_folder = str(tmp_path / "new_frames_folder")

        # Verify folder doesn't exist yet
        assert not os.path.exists(output_folder)

        mock_clip = MagicMock()
        mock_clip.duration = 5.0
        mock_clip.fps = 30
        mock_clip.get_frame = MagicMock(return_value=np.zeros((480, 640, 3), dtype=np.uint8))

        mock_cv2 = MagicMock()
        mock_cv2.COLOR_RGB2BGR = 4
        mock_cv2.cvtColor = MagicMock(return_value=np.zeros((480, 640, 3), dtype=np.uint8))
        mock_cv2.putText = MagicMock(return_value=np.zeros((480, 640, 3), dtype=np.uint8))
        mock_cv2.imwrite = MagicMock(return_value=True)

        with (
            patch("moviepy.VideoFileClip", return_value=mock_clip),
            patch("mini_videorag.utils.clip_video.cv2", mock_cv2),
        ):
            from mini_videorag.utils.clip_video import video_to_images

            video_to_images(video_path, output_folder, num_frames=2)

            # Verify folder was created
            assert os.path.exists(output_folder)
