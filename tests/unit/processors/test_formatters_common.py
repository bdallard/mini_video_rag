"""Common formatter tests 

This module contains tests that apply uniformly to ALL formatters:
- Failed result handling
- Empty result handling

Processor-specific edge cases remain in their respective test files.
"""

import pytest
from mini_videorag.core.processor import ProcessorResult
from mini_videorag.processors.ocr.formatter import format_ocr
from mini_videorag.processors.person_detection.formatter import format_person_detection
from mini_videorag.processors.object_detection.formatter import format_object_detection
from mini_videorag.processors.frame_extraction.formatter import format_frame_extraction
from mini_videorag.processors.music_detection.formatter import format_music_detection
from mini_videorag.processors.content_safety.formatter import format_content_safety
from mini_videorag.processors.subtitle_check.formatter import format_subtitle_check


@pytest.mark.unit
class TestFormatterCommon:
    """Common tests that apply to all formatters."""

    @pytest.mark.parametrize(
        "processor_name,formatter_func",
        [
            ("ocr", format_ocr),
            ("person_detection", format_person_detection),
            ("object_detection", format_object_detection),
            ("frame_extraction", format_frame_extraction),
            ("music_detection", format_music_detection),
            ("content_safety", format_content_safety),
            ("subtitle_check", format_subtitle_check),
        ],
    )
    def test_formatter_handles_failed_result(self, processor_name, formatter_func):
        """All formatters should handle failed results uniformly."""
        result = ProcessorResult(
            processor_name=processor_name,
            video_id="test_123",
            success=False,
            error="Test error",
        )

        output = formatter_func(result)

        assert "failed" in output.summary_line.lower()
        assert output.is_empty is True

    @pytest.mark.parametrize(
        "processor_name,formatter_func,empty_data",
        [
            ("ocr", format_ocr, {"all_text": [], "unique_text": []}),
            (
                "person_detection",
                format_person_detection,
                {"has_person": False, "person_percentage": 0.0},
            ),
            (
                "object_detection",
                format_object_detection,
                {"unique_objects": [], "object_counts": {}, "total_detections": 0},
            ),
            (
                "frame_extraction",
                format_frame_extraction,
                {"frames_extracted": 0, "total_duration": 10.0},
            ),
            (
                "music_detection",
                format_music_detection,
                {"has_music": False, "music_percentage": 0.0},
            ),
            # Note: subtitle_check not included - it returns is_empty=False even when no subtitles detected
        ],
    )
    def test_formatter_handles_empty_result(self, processor_name, formatter_func, empty_data):
        """All formatters should handle empty/no-data results correctly."""
        result = ProcessorResult(
            processor_name=processor_name,
            video_id="test_123",
            success=True,
            data=empty_data,
        )

        output = formatter_func(result)

        assert output.is_empty is True
