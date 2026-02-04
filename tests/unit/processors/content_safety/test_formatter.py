"""Tests for content_safety formatter."""

import pytest


class TestContentSafetyFormatter:
    """Test content_safety formatter."""

    def test_success_safe_content(self):
        """Test formatting safe content."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.content_safety.formatter import (
            format_content_safety,
        )

        result = ProcessorResult(
            processor_name="content_safety",
            video_id="test_123",
            success=True,
            data={
                "has_safety_issues": False,
                "safety_issues": [],
                "frames_analyzed": 10,
            },
        )

        output = format_content_safety(result)

        assert "safe" in output.summary_line.lower()
        assert output.rag_metadata["visual_safety_has_issues"] is False
        assert output.rag_metadata["visual_safety_issues_count"] == 0

    def test_success_with_issues(self):
        """Test formatting content with safety issues."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.content_safety.formatter import (
            format_content_safety,
        )

        result = ProcessorResult(
            processor_name="content_safety",
            video_id="test_123",
            success=True,
            data={
                "has_safety_issues": True,
                "safety_issues": ["nsfw", "violence"],
                "frames_analyzed": 10,
            },
        )

        output = format_content_safety(result)

        assert "2 safety issues" in output.summary_line
        assert output.rag_metadata["visual_safety_has_issues"] is True
        assert output.rag_metadata["visual_safety_issues_count"] == 2
