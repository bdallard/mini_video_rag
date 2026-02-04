"""Tests for subtitle_check formatter."""

import pytest


class TestSubtitleCheckFormatter:
    """Test subtitle_check formatter."""

    def test_success_with_subtitles(self):
        """Test formatting with subtitles detected."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.subtitle_check.formatter import (
            format_subtitle_check,
        )

        result = ProcessorResult(
            processor_name="subtitle_check",
            video_id="test_123",
            success=True,
            data={
                "has_subtitles": True,
                "subtitle_presence_score": 0.85,
                "ocr_frame_coverage": 45.0,
            },
        )

        output = format_subtitle_check(result)

        assert "detected" in output.summary_line
        assert output.rag_metadata["has_subtitles"] is True
        assert output.is_empty is False

    def test_with_ngram_details(self):
        """Test formatting with n-gram matching details."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.subtitle_check.formatter import (
            format_subtitle_check,
        )

        result = ProcessorResult(
            processor_name="subtitle_check",
            video_id="test_123",
            success=True,
            data={
                "has_subtitles": True,
                "subtitle_presence_score": 0.92,
                "ocr_frame_coverage": 65.0,
                "match_count": 45,
                "total_ngrams": 50,
            },
            metadata={
                "fuzzy_matching": True,
                "subtitle_presence_threshold": 0.7,
            },
        )

        output = format_subtitle_check(result)

        assert "N-gram matches: 45/50" in output.content_text
        assert "fuzzy=True" in output.detail_line
        assert "threshold=0.7" in output.detail_line
