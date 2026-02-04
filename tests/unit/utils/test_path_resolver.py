"""Unit tests for video path resolver utility."""

import os
import tempfile
from unittest.mock import MagicMock, patch, mock_open

import pytest

from mini_videorag.utils.path_resolver import resolve_video_path


class TestResolveVideoPath:
    """Test suite for resolve_video_path function."""

    def test_local_path_exists(self):
        """Test resolving a local path that exists."""
        # Create a temporary file
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
            tmp_path = tmp.name

        try:
            # Should return the same path
            result = resolve_video_path(tmp_path)
            assert result == tmp_path
        finally:
            # Cleanup
            os.unlink(tmp_path)

    def test_local_path_not_found(self):
        """Test resolving a local path that doesn't exist."""
        non_existent = "/path/to/nonexistent/video.mp4"

        with pytest.raises(FileNotFoundError) as exc_info:
            resolve_video_path(non_existent)

        assert "Video file not found" in str(exc_info.value)
        assert non_existent in str(exc_info.value)

    @patch("mini_videorag.utils.download_video.download_video_from_url")
    def test_http_url_download(self, mock_download):
        """Test downloading from HTTP URL."""
        video_url = "http://example.com/video.mp4"

        # Mock download function
        def mock_download_impl(url, dest):
            # Create the destination file
            with open(dest, "w", encoding="utf-8") as f:
                f.write("fake video content")

        mock_download.side_effect = mock_download_impl

        # Resolve URL
        result = resolve_video_path(video_url)

        # Should have called download
        assert mock_download.called
        assert mock_download.call_args[0][0] == video_url

        # Result should be a local path
        assert os.path.exists(result)
        assert result.endswith("video.mp4")

        # Cleanup
        if os.path.exists(result):
            os.unlink(result)
        # Cleanup temp directory
        temp_dir = os.path.dirname(result)
        if os.path.exists(temp_dir) and temp_dir.startswith("/tmp/videorag_"):
            os.rmdir(temp_dir)

    @patch("mini_videorag.utils.download_video.download_video_from_url")
    def test_https_url_download(self, mock_download):
        """Test downloading from HTTPS URL."""
        video_url = "https://example.com/path/to/video.mp4"

        # Mock download function
        def mock_download_impl(url, dest):
            with open(dest, "w", encoding="utf-8") as f:
                f.write("fake video content")

        mock_download.side_effect = mock_download_impl

        # Resolve URL
        result = resolve_video_path(video_url)

        # Should have called download
        assert mock_download.called
        assert mock_download.call_args[0][0] == video_url

        # Result should be a local path
        assert os.path.exists(result)
        assert result.endswith("video.mp4")

        # Cleanup
        if os.path.exists(result):
            os.unlink(result)
        temp_dir = os.path.dirname(result)
        if os.path.exists(temp_dir) and temp_dir.startswith("/tmp/videorag_"):
            os.rmdir(temp_dir)

    @patch("mini_videorag.utils.download_video.download_video_from_url")
    def test_http_url_with_custom_temp_dir(self, mock_download):
        """Test HTTP download with custom temp directory."""
        video_url = "https://example.com/video.mp4"

        # Create custom temp dir
        with tempfile.TemporaryDirectory() as custom_temp:
            # Mock download
            def mock_download_impl(url, dest):
                with open(dest, "w", encoding="utf-8") as f:
                    f.write("fake video")

            mock_download.side_effect = mock_download_impl

            # Resolve with custom temp dir
            result = resolve_video_path(video_url, temp_dir=custom_temp)

            # Should use custom temp dir
            assert result.startswith(custom_temp)
            assert os.path.exists(result)

    @patch("mini_videorag.storage.factory.StorageFactory")
    def test_s3_path_download(self, mock_storage_factory):
        """Test downloading from S3 path."""
        s3_path = "s3://my-bucket/videos/test.mp4"

        # Mock storage instance
        mock_storage = MagicMock()
        mock_storage.bucket_name = "my-bucket"

        def mock_download_to_path(key, local_path):
            # Create the file
            with open(local_path, "w", encoding="utf-8") as f:
                f.write("fake s3 video")

        mock_storage.download_to_path.side_effect = mock_download_to_path
        mock_storage_factory.from_env.return_value = mock_storage

        # Resolve S3 path
        result = resolve_video_path(s3_path)

        # Should have called storage factory
        assert mock_storage_factory.from_env.called

        # Should have called download_to_path with correct key
        assert mock_storage.download_to_path.called
        call_args = mock_storage.download_to_path.call_args[0]
        assert call_args[0] == "videos/test.mp4"  # key

        # Result should be a local path
        assert os.path.exists(result)
        assert result.endswith("test.mp4")

        # Cleanup
        if os.path.exists(result):
            os.unlink(result)
        temp_dir = os.path.dirname(result)
        if os.path.exists(temp_dir) and temp_dir.startswith("/tmp/videorag_"):
            os.rmdir(temp_dir)

    @patch("mini_videorag.storage.factory.StorageFactory")
    def test_s3_path_with_different_bucket(self, mock_storage_factory):
        """Test S3 path with bucket different from env var."""
        s3_path = "s3://other-bucket/video.mp4"

        # Mock storage instances
        mock_storage_env = MagicMock()
        mock_storage_env.bucket_name = "default-bucket"

        mock_storage_custom = MagicMock()

        def mock_download(key, local_path):
            with open(local_path, "w", encoding="utf-8") as f:
                f.write("fake video")

        mock_storage_custom.download_to_path.side_effect = mock_download

        mock_storage_factory.from_env.return_value = mock_storage_env
        mock_storage_factory.create.return_value = mock_storage_custom

        # Resolve S3 path
        result = resolve_video_path(s3_path)

        # Should have detected bucket mismatch and created new storage
        assert mock_storage_factory.create.called
        create_kwargs = mock_storage_factory.create.call_args[1]
        assert create_kwargs["bucket_name"] == "other-bucket"

        # Should have downloaded from custom storage
        assert mock_storage_custom.download_to_path.called

        # Cleanup
        if os.path.exists(result):
            os.unlink(result)
        temp_dir = os.path.dirname(result)
        if os.path.exists(temp_dir) and temp_dir.startswith("/tmp/videorag_"):
            os.rmdir(temp_dir)

    def test_s3_path_missing_key(self):
        """Test S3 path with missing key."""
        s3_path = "s3://bucket-only"

        with pytest.raises(ValueError) as exc_info:
            resolve_video_path(s3_path)

        assert "Invalid S3 path (missing key)" in str(exc_info.value)

    @patch("mini_videorag.storage.factory.StorageFactory")
    def test_s3_download_failure(self, mock_storage_factory):
        """Test S3 download failure."""
        s3_path = "s3://bucket/video.mp4"

        # Mock storage that fails
        mock_storage = MagicMock()
        mock_storage.bucket_name = "bucket"
        mock_storage.download_to_path.side_effect = Exception("S3 download failed")
        mock_storage_factory.from_env.return_value = mock_storage

        with pytest.raises(ValueError) as exc_info:
            resolve_video_path(s3_path)

        assert "Failed to download from S3 path" in str(exc_info.value)
        assert "S3 download failed" in str(exc_info.value)

    def test_unsupported_path_type(self):
        """Test unsupported path format."""
        unsupported_path = "ftp://example.com/video.mp4"

        with pytest.raises(ValueError) as exc_info:
            resolve_video_path(unsupported_path)

        assert "Unsupported video path format" in str(exc_info.value)

    @patch("mini_videorag.utils.download_video.download_video_from_url")
    def test_http_url_without_filename(self, mock_download):
        """Test HTTP URL that doesn't have a filename in path."""
        video_url = "https://example.com/"

        def mock_download_impl(url, dest):
            with open(dest, "w", encoding="utf-8") as f:
                f.write("fake video")

        mock_download.side_effect = mock_download_impl

        # Resolve URL
        result = resolve_video_path(video_url)

        # Should use default filename
        assert result.endswith("video.mp4")
        assert os.path.exists(result)

        # Cleanup
        if os.path.exists(result):
            os.unlink(result)
        temp_dir = os.path.dirname(result)
        if os.path.exists(temp_dir) and temp_dir.startswith("/tmp/videorag_"):
            os.rmdir(temp_dir)

    @patch("mini_videorag.storage.factory.StorageFactory")
    def test_s3_path_without_filename(self, mock_storage_factory):
        """Test S3 path without filename (directory-like key)."""
        s3_path = "s3://bucket/videos/"

        mock_storage = MagicMock()
        mock_storage.bucket_name = "bucket"

        def mock_download(key, local_path):
            with open(local_path, "w", encoding="utf-8") as f:
                f.write("fake video")

        mock_storage.download_to_path.side_effect = mock_download
        mock_storage_factory.from_env.return_value = mock_storage

        # Resolve S3 path
        result = resolve_video_path(s3_path)

        # Should use default filename
        assert result.endswith("video.mp4")
        assert os.path.exists(result)

        # Cleanup
        if os.path.exists(result):
            os.unlink(result)
        temp_dir = os.path.dirname(result)
        if os.path.exists(temp_dir) and temp_dir.startswith("/tmp/videorag_"):
            os.rmdir(temp_dir)
