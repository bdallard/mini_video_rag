"""Tests for object_detection formatter."""

import pytest


class TestObjectDetectionFormatter:
    """Test object_detection formatter."""

    def test_success_with_objects(self):
        """Test formatting with objects detected."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.object_detection.formatter import (
            format_object_detection,
        )

        result = ProcessorResult(
            processor_name="object_detection",
            video_id="test_123",
            success=True,
            data={
                "unique_objects": ["person", "car", "dog"],
                "object_counts": {"person": 5, "car": 2, "dog": 1},
                "total_detections": 8,
                "frames_analyzed": 10,
            },
        )

        output = format_object_detection(result)

        assert "person" in output.summary_line
        assert "person" in output.rag_metadata["visual_objects_detected"]
        assert output.is_empty is False

    def test_with_many_objects(self):
        """Test formatting with >5 objects to trigger preview truncation."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.object_detection.formatter import (
            format_object_detection,
        )

        result = ProcessorResult(
            processor_name="object_detection",
            video_id="test_123",
            success=True,
            data={
                "unique_objects": [
                    "person",
                    "car",
                    "dog",
                    "cat",
                    "bicycle",
                    "motorcycle",
                    "bus",
                ],
                "object_counts": {
                    "person": 10,
                    "car": 5,
                    "dog": 3,
                    "cat": 2,
                    "bicycle": 1,
                    "motorcycle": 1,
                    "bus": 1,
                },
                "total_detections": 23,
                "frames_analyzed": 10,
            },
            metadata={"confidence_threshold": 0.5},
        )

        output = format_object_detection(result)

        assert "+2 more" in output.summary_line
        assert "confidence_threshold=0.5" in output.detail_line
