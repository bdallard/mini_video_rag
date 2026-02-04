"""Minimal tests for N-gram subtitle check processor."""

import pytest


class TestNgramSubtitleCheckProcessor:
    """Test N-gram subtitle check processor."""

    def test_missing_required_inputs(self):
        """Test process with missing required inputs."""
        from mini_videorag.processors.subtitle_check.ngram_matcher import (
            NgramSubtitleCheckProcessor,
        )
        from mini_videorag.core.processor import ProcessorResult

        processor = NgramSubtitleCheckProcessor()

        # Missing both inputs
        result = processor.process(video_path="test.mp4", video_id="test_123")
        assert result.success is False
        assert "ocr_result and transcription_result are required" in result.error

        # Missing transcription
        ocr_result = ProcessorResult(
            processor_name="ocr", video_id="test_123", success=True, data={}
        )
        result = processor.process(
            video_path="test.mp4", video_id="test_123", ocr_result=ocr_result
        )
        assert result.success is False
        assert "required" in result.error

    def test_failed_dependencies(self):
        """Test process when dependencies failed."""
        from mini_videorag.processors.subtitle_check.ngram_matcher import (
            NgramSubtitleCheckProcessor,
        )
        from mini_videorag.core.processor import ProcessorResult

        processor = NgramSubtitleCheckProcessor()

        # OCR failed
        ocr_result = ProcessorResult(
            processor_name="ocr",
            video_id="test_123",
            success=False,
            error="OCR failed",
        )
        transcription_result = ProcessorResult(
            processor_name="transcription", video_id="test_123", success=True, data={}
        )

        result = processor.process(
            video_path="test.mp4",
            video_id="test_123",
            ocr_result=ocr_result,
            transcription_result=transcription_result,
        )
        assert result.success is False
        assert "OCR or transcription failed" in result.error

    def test_successful_processing_with_mock_data(self):
        """Test successful processing with mock OCR and transcription data."""
        from mini_videorag.processors.subtitle_check.ngram_matcher import (
            NgramSubtitleCheckProcessor,
        )
        from mini_videorag.core.processor import ProcessorResult

        processor = NgramSubtitleCheckProcessor()

        # Mock OCR result with text
        ocr_result = ProcessorResult(
            processor_name="ocr",
            video_id="test_123",
            success=True,
            data={
                "all_text": ["Hello", "World", "Test"],
                "filtered_tokens": ["hello", "world", "test"],
                "text_count": 3,
                "frames_with_text": 3,
            },
            metadata={"frames_processed": 3},
        )

        # Mock transcription result
        transcription_result = ProcessorResult(
            processor_name="transcription",
            video_id="test_123",
            success=True,
            data={
                "original_transcript": "Hello World Test",
                "english_transcript": "Hello World Test",
            },
        )

        result = processor.process(
            video_path="test.mp4",
            video_id="test_123",
            ocr_result=ocr_result,
            transcription_result=transcription_result,
        )

        assert result.success is True
        assert "has_subtitles" in result.data
        assert "subtitle_presence_score" in result.data
        assert isinstance(result.data["has_subtitles"], bool)
        assert isinstance(result.data["subtitle_presence_score"], (int, float))
