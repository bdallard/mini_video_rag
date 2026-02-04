"""Tests for OCR formatter."""

import pytest


class TestOCRFormatter:
    """Test OCR formatter."""

    def test_success_with_text(self):
        """Test formatting with OCR text."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.ocr.formatter import format_ocr

        result = ProcessorResult(
            processor_name="ocr",
            video_id="test_123",
            success=True,
            data={
                "all_text": ["hello", "world"],
                "frames_with_text": 2,
                "frames_processed": 5,
                "text_count": 2,
                "detected_language": "en",
            },
        )

        output = format_ocr(result)

        assert "hello world" in output.summary_line
        assert output.rag_metadata["visual_ocr_text_count"] == 2
        assert output.is_empty is False

    def test_with_filtered_tokens(self):
        """Test formatting with filtered tokens (enhanced OCR)."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.ocr.formatter import format_ocr

        result = ProcessorResult(
            processor_name="ocr",
            video_id="test_123",
            success=True,
            data={
                "all_text": ["hello", "world", "the", "and"],
                "filtered_tokens": ["hello", "world"],
                "filtered_token_count": 2,
                "frames_with_text": 3,
                "frames_processed": 10,
                "text_count": 4,
            },
            metadata={"languages": ["en", "fr"]},
        )

        output = format_ocr(result)

        assert "hello world" in output.summary_line
        assert "filtered_tokens=2" in output.detail_line
        assert "languages=en,fr" in output.detail_line

    def test_with_long_text_truncation(self):
        """Test formatting with text preview truncation."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.ocr.formatter import format_ocr

        result = ProcessorResult(
            processor_name="ocr",
            video_id="test_123",
            success=True,
            data={
                "all_text": ["verylongtextword" * 10],
                "frames_with_text": 1,
                "frames_processed": 5,
            },
        )

        output = format_ocr(result)

        assert "..." in output.summary_line
        assert len(output.summary_line) < 100
