"""Tests for frame_extraction formatter."""

import pytest


class TestFrameExtractionFormatter:
    """Test frame_extraction formatter."""

    def test_success_with_frames(self):
        """Test formatting with frames extracted."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.frame_extraction.formatter import (
            format_frame_extraction,
        )

        result = ProcessorResult(
            processor_name="frame_extraction",
            video_id="test_123",
            success=True,
            data={
                "num_frames": 10,
                "frames_extracted": 10,
                "frames_dir": "/tmp/frames",
            },
        )

        output = format_frame_extraction(result)

        assert "10 frames" in output.summary_line
        assert output.rag_metadata["video_frame_count"] == 10
        assert output.is_empty is False

    def test_with_duplicates_removed(self):
        """Test formatting with duplicate removal."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.frame_extraction.formatter import (
            format_frame_extraction,
        )

        result = ProcessorResult(
            processor_name="frame_extraction",
            video_id="test_123",
            success=True,
            data={
                "num_frames": 8,
                "frames_extracted": 12,
                "duplicates_removed": 4,
                "eliminate_duplicates_enabled": True,
            },
        )

        output = format_frame_extraction(result)

        assert "8 frames" in output.summary_line
        assert "from 12 extracted" in output.summary_line
        assert "4 duplicates removed" in output.summary_line
        assert "dedup_enabled=True" in output.detail_line
