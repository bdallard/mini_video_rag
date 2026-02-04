"""Tests for person_detection formatter."""

import pytest


class TestPersonDetectionFormatter:
    """Test person_detection formatter."""

    def test_success_with_person(self):
        """Test formatting with person detected."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.person_detection.formatter import (
            format_person_detection,
        )

        result = ProcessorResult(
            processor_name="person_detection",
            video_id="test_123",
            success=True,
            data={
                "has_person": True,
                "person_percentage": 85.5,
                "frames_with_person": 17,
                "total_frames": 20,
            },
        )

        output = format_person_detection(result)

        assert "detected" in output.summary_line
        assert output.rag_metadata["visual_has_person"] is True
        assert output.is_empty is False
