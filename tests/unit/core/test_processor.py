"""Tests for core processor classes."""

import pytest


class TestProcessorResult:
    """Test ProcessorResult edge cases."""

    def test_metadata_property_access(self):
        """Test metadata property with dict access."""
        from mini_videorag.core.processor import ProcessorResult

        result = ProcessorResult(
            processor_name="test",
            video_id="vid_123",
            success=True,
            data={"key": "value"},
            metadata={"meta_key": "meta_value"},
        )

        # Test dict-style access
        assert result.metadata["meta_key"] == "meta_value"
        assert result.metadata.get("missing", "default") == "default"

    def test_data_property_access(self):
        """Test data property with dict access."""
        from mini_videorag.core.processor import ProcessorResult

        result = ProcessorResult(
            processor_name="test",
            video_id="vid_123",
            success=True,
            data={"nested": {"key": "value"}},
        )

        # Test dict-style access
        assert result.data["nested"]["key"] == "value"
        assert result.data.get("missing", {}) == {}
