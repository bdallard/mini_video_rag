"""Minimal tests for OpenAI Whisper transcription processor."""

import os
import pytest
from unittest.mock import Mock


class TestOpenAIWhisperProcessor:
    """Test OpenAI Whisper transcription processor."""

    def test_initialization_with_client(self):
        """Test processor initialization with OpenAI client."""
        from mini_videorag.processors.transcription.openai_whisper import (
            OpenAIWhisperProcessor,
        )

        mock_client = Mock()
        processor = OpenAIWhisperProcessor(openai_client=mock_client)
        assert processor.openai_client == mock_client
        assert processor.provider == "openai_whisper"
        assert processor.name == "transcription"
        assert processor.requires_audio is True
        assert processor.requires_video is False  # Only needs audio

    def test_initialization_without_client_no_api_key(self, monkeypatch):
        """Test initialization without client and no API key raises error."""
        from mini_videorag.processors.transcription.openai_whisper import (
            OpenAIWhisperProcessor,
        )

        # Remove API key from environment
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)

        with pytest.raises(ValueError, match="openai_client not provided"):
            OpenAIWhisperProcessor()

    def test_initialization_without_client_with_api_key(self, monkeypatch):
        """Test initialization without client but with API key."""
        from mini_videorag.processors.transcription.openai_whisper import (
            OpenAIWhisperProcessor,
        )

        # Set API key
        monkeypatch.setenv("OPENAI_API_KEY", "test-key-123")

        processor = OpenAIWhisperProcessor()
        assert processor.openai_client is not None
        assert processor.provider == "openai_whisper"

    def test_invalid_video_path(self):
        """Test process with invalid video path."""
        from mini_videorag.processors.transcription.openai_whisper import (
            OpenAIWhisperProcessor,
        )

        mock_client = Mock()
        processor = OpenAIWhisperProcessor(openai_client=mock_client)
        result = processor.process(video_path="/nonexistent/video.mp4", video_id="test_video")
        assert result.success is False
        assert result.error is not None
