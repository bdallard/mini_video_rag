"""Tests for HuggingFace Whisper transcription processor."""

import os
import pytest


@pytest.mark.unit
class TestHFWhisperProcessor:
    """Test HuggingFace Whisper transcription processor."""

    def test_invalid_video_path(self):
        """Test process with invalid video path."""
        from mini_videorag.processors.transcription.hf_whisper import (
            HFWhisperProcessor,
        )

        processor = HFWhisperProcessor()
        result = processor.process(video_path="/nonexistent/video.mp4", video_id="test_video")
        assert (
            result.success is False
        ), f"Process should fail with invalid path, got success={result.success}"
        assert result.error is not None, "Error message should be set for invalid video path"

    @pytest.mark.integration
    @pytest.mark.requires_download
    def test_model_loading(self):
        """Test that the HF Whisper model can be loaded successfully."""
        from mini_videorag.processors.transcription.hf_whisper import (
            HFWhisperProcessor,
        )

        processor = HFWhisperProcessor(model_id="openai/whisper-large-v3")

        # Initialize the pipeline to test model loading
        processor._init_pipeline()

        assert processor._pipe is not None, "Pipeline should be initialized successfully"
        assert processor.device in [
            "cuda:0",
            "mps",
            "cpu",
        ], f"Device should be one of [cuda:0, mps, cpu], got '{processor.device}'"

    @pytest.mark.integration
    @pytest.mark.slow
    @pytest.mark.requires_download
    def test_transcription_with_real_video(self, real_test_video_path):
        """Test transcription on a real video file."""
        from mini_videorag.processors.transcription.hf_whisper import (
            HFWhisperProcessor,
        )

        processor = HFWhisperProcessor(model_id="openai/whisper-large-v3")

        result = processor.process(video_path=real_test_video_path, video_id="test_video")

        assert result.success is True, f"Transcription should succeed, got error: {result.error}"
        assert (
            result.data is not None
        ), "Result data should not be None for successful transcription"
        assert (
            "original_transcript" in result.data
        ), f"Result should contain 'original_transcript' key, got keys: {result.data.keys()}"
        assert len(result.data["original_transcript"]) > 0, "Transcript should not be empty"

    def test_factory_creation(self):
        """Test that HF Whisper processor can be created via ProcessorFactory."""
        from mini_videorag.processors import ProcessorFactory

        config = {
            "transcription": {
                "provider": "hf_whisper",
                "model_id": "openai/whisper-large-v3",
            }
        }

        factory = ProcessorFactory(config)
        processor = factory.create("transcription")

        assert processor is not None, "Factory should create HF Whisper processor"
        assert (
            processor.provider == "hf_whisper"
        ), f"Expected provider 'hf_whisper', got '{processor.provider}'"
        assert (
            processor.model_id == "openai/whisper-large-v3"
        ), f"Expected model 'openai/whisper-large-v3', got '{processor.model_id}'"
