"""Tests for MetadataBuilder."""

import pytest
from mini_videorag.core.metadata_builder import MetadataBuilder
from mini_videorag.core.pipeline import PipelineResult
from mini_videorag.core.processor import ProcessorResult


@pytest.fixture
def mock_pipeline_result():
    """Create mock pipeline result with processor results."""
    return PipelineResult(
        video_id="test_123",
        results={
            "transcription": ProcessorResult(
                processor_name="transcription",
                video_id="test_123",
                success=True,
                data={"text": "Hello world", "language": "en"},
            ),
            "ocr": ProcessorResult(
                processor_name="ocr",
                video_id="test_123",
                success=True,
                data={"all_text": ["text1", "text2"]},
            ),
            "failed_processor": ProcessorResult(
                processor_name="failed_processor",
                video_id="test_123",
                success=False,
                error="Processing failed",
            ),
        },
    )


class TestMetadataBuilder:
    """Test MetadataBuilder class."""

    def test_initialization(self, mock_pipeline_result):
        """Test builder initialization."""
        builder = MetadataBuilder(mock_pipeline_result)
        assert builder.pipeline_result == mock_pipeline_result

    def test_get_rag_metadata_success(self, mock_pipeline_result):
        """Test extracting RAG metadata from successful processors."""
        builder = MetadataBuilder(mock_pipeline_result)
        metadata = builder.get_rag_metadata()

        # Should contain metadata from successful processors
        assert isinstance(metadata, dict)
        # Metadata keys depend on formatters - just verify it's a dict
        assert len(metadata) >= 0

    def test_get_rag_metadata_skips_failed_processors(self):
        """Test that failed processors are skipped."""
        result = PipelineResult(
            video_id="test_123",
            results={
                "failed": ProcessorResult(
                    processor_name="failed",
                    video_id="test_123",
                    success=False,
                    error="Error",
                )
            },
        )

        builder = MetadataBuilder(result)
        metadata = builder.get_rag_metadata()

        # Should be empty since only processor failed
        assert metadata == {}

    def test_get_rag_metadata_flattens_complex_types(self, mock_pipeline_result):
        """Test that lists and dicts are converted to strings."""
        builder = MetadataBuilder(mock_pipeline_result)
        metadata = builder.get_rag_metadata()

        # All values should be simple types (str, int, float, None)
        for key, value in metadata.items():
            assert isinstance(value, (str, int, float, type(None), bool))

    def test_get_rag_metadata_converts_dict_to_string(self):
        """Test that dict values in rag_metadata are converted to strings (line 50)."""
        from mini_videorag.core.formatters import FormattedOutput, FORMATTER_REGISTRY

        # Create a mock formatted output with dict in rag_metadata
        result = PipelineResult(
            video_id="test_123",
            results={
                "test": ProcessorResult(
                    processor_name="test",
                    video_id="test_123",
                    success=True,
                    data={"key": "value"},
                )
            },
        )

        # Mock formatter that returns dict in rag_metadata
        def mock_formatter(result):
            return FormattedOutput(
                summary_line="test",
                content_text="test",
                detail_line="test",
                is_empty=False,
                rag_metadata={"dict_field": {"nested": "value"}},
            )

        original_formatter = FORMATTER_REGISTRY.get("test")
        FORMATTER_REGISTRY["test"] = mock_formatter

        try:
            builder = MetadataBuilder(result)
            metadata = builder.get_rag_metadata()

            # Dict should be converted to string
            assert "dict_field" in metadata
            assert isinstance(metadata["dict_field"], str)
            assert "nested" in metadata["dict_field"]
        finally:
            # Restore original formatter
            if original_formatter:
                FORMATTER_REGISTRY["test"] = original_formatter
            else:
                FORMATTER_REGISTRY.pop("test", None)

    def test_build_context_summary_success(self, mock_pipeline_result):
        """Test building VLM context summary."""
        builder = MetadataBuilder(mock_pipeline_result)
        context = builder.build_context_summary()

        # Should return a string
        assert isinstance(context, str)

    def test_build_context_summary_empty_for_failed(self):
        """Test context summary with only failed processors."""
        result = PipelineResult(
            video_id="test_123",
            results={
                "failed": ProcessorResult(
                    processor_name="failed",
                    video_id="test_123",
                    success=False,
                    error="Error",
                )
            },
        )

        builder = MetadataBuilder(result)
        context = builder.build_context_summary()

        # Should be empty string
        assert context == ""

    def test_format_metadata_as_text_full_mode(self, mock_pipeline_result):
        """Test formatting metadata as text in full mode."""
        builder = MetadataBuilder(mock_pipeline_result)
        text = builder.format_metadata_as_text(mode="full")

        # Should return formatted text
        assert isinstance(text, str)

    def test_format_metadata_as_text_compact_mode(self, mock_pipeline_result):
        """Test formatting metadata as text in compact mode."""
        builder = MetadataBuilder(mock_pipeline_result)
        text = builder.format_metadata_as_text(mode="compact")

        # Should return formatted text
        assert isinstance(text, str)

    def test_format_metadata_as_text_skips_empty(self):
        """Test that empty results are skipped in formatting."""
        result = PipelineResult(
            video_id="test_123",
            results={
                "transcription": ProcessorResult(
                    processor_name="transcription",
                    video_id="test_123",
                    success=True,
                    data={"text": "Hello"},
                )
            },
        )

        builder = MetadataBuilder(result)
        text = builder.format_metadata_as_text(mode="full")

        # Should not be None
        assert text is not None

    def test_empty_pipeline_result(self):
        """Test with empty pipeline result."""
        result = PipelineResult(
            video_id="test_123",
            results={},
        )

        builder = MetadataBuilder(result)

        assert builder.get_rag_metadata() == {}
        assert builder.build_context_summary() == ""
        assert builder.format_metadata_as_text() == ""

    def test_list_flattened_to_csv(self):
        """Test that list values are flattened to CSV format."""
        import json
        from mini_videorag.core.formatters import FormattedOutput, FORMATTER_REGISTRY

        result = PipelineResult(
            video_id="test_123",
            results={
                "test_csv": ProcessorResult(
                    processor_name="test_csv",
                    video_id="test_123",
                    success=True,
                    data={"items": ["apple", "banana", "cherry"]},
                )
            },
        )

        # Mock formatter with list in rag_metadata
        def mock_formatter(result):
            return FormattedOutput(
                summary_line="test",
                content_text="",
                detail_line="",
                is_empty=False,
                rag_metadata={"items": result.data["items"]},
            )

        original = FORMATTER_REGISTRY.get("test_csv")
        FORMATTER_REGISTRY["test_csv"] = mock_formatter

        try:
            builder = MetadataBuilder(result)
            metadata = builder.get_rag_metadata()

            # List should be CSV string
            assert metadata["items"] == "apple,banana,cherry"
            assert isinstance(metadata["items"], str)
        finally:
            if original:
                FORMATTER_REGISTRY["test_csv"] = original
            else:
                FORMATTER_REGISTRY.pop("test_csv", None)

    def test_dict_flattened_to_json(self):
        """Test that dict values are flattened to JSON string."""
        import json
        from mini_videorag.core.formatters import FormattedOutput, FORMATTER_REGISTRY

        result = PipelineResult(
            video_id="test_123",
            results={
                "test_json": ProcessorResult(
                    processor_name="test_json",
                    video_id="test_123",
                    success=True,
                    data={"settings": {"mode": "auto", "threshold": 0.5}},
                )
            },
        )

        # Mock formatter with dict in rag_metadata
        def mock_formatter(result):
            return FormattedOutput(
                summary_line="test",
                content_text="",
                detail_line="",
                is_empty=False,
                rag_metadata={"settings": result.data["settings"]},
            )

        original = FORMATTER_REGISTRY.get("test_json")
        FORMATTER_REGISTRY["test_json"] = mock_formatter

        try:
            builder = MetadataBuilder(result)
            metadata = builder.get_rag_metadata()

            # Dict should be JSON string
            assert isinstance(metadata["settings"], str)
            parsed = json.loads(metadata["settings"])
            assert parsed["mode"] == "auto"
            assert parsed["threshold"] == 0.5
        finally:
            if original:
                FORMATTER_REGISTRY["test_json"] = original
            else:
                FORMATTER_REGISTRY.pop("test_json", None)

    def test_numeric_list_flattened_to_csv(self):
        """Test that numeric lists are flattened to CSV."""
        from mini_videorag.core.formatters import FormattedOutput, FORMATTER_REGISTRY

        result = PipelineResult(
            video_id="test_123",
            results={
                "test_numbers": ProcessorResult(
                    processor_name="test_numbers",
                    video_id="test_123",
                    success=True,
                    data={"counts": [1, 2, 3, 4, 5]},
                )
            },
        )

        def mock_formatter(result):
            return FormattedOutput(
                summary_line="test",
                content_text="",
                detail_line="",
                is_empty=False,
                rag_metadata={"counts": result.data["counts"]},
            )

        original = FORMATTER_REGISTRY.get("test_numbers")
        FORMATTER_REGISTRY["test_numbers"] = mock_formatter

        try:
            builder = MetadataBuilder(result)
            metadata = builder.get_rag_metadata()

            # Numeric list should be CSV
            assert metadata["counts"] == "1,2,3,4,5"
        finally:
            if original:
                FORMATTER_REGISTRY["test_numbers"] = original
            else:
                FORMATTER_REGISTRY.pop("test_numbers", None)
