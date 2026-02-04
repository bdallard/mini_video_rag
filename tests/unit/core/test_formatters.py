"""Tests for formatter registry."""

import pytest
from mini_videorag.core.formatters import (
    FormattedOutput,
    register_formatter,
    get_formatter,
    default_formatter,
    FORMATTER_REGISTRY,
)
from mini_videorag.core.processor import ProcessorResult


class TestFormattedOutput:
    """Test FormattedOutput dataclass."""

    def test_basic_initialization(self):
        """Test creating FormattedOutput with required fields."""
        output = FormattedOutput(
            summary_line="TEST: ok",
            content_text="Content",
            detail_line="success",
            is_empty=False,
        )

        assert output.summary_line == "TEST: ok"
        assert output.content_text == "Content"
        assert output.detail_line == "success"
        assert output.is_empty is False
        assert output.rag_metadata == {}
        assert output.vlm_context == ""

    def test_with_optional_fields(self):
        """Test FormattedOutput with optional fields."""
        output = FormattedOutput(
            summary_line="TEST: ok",
            content_text="Content",
            detail_line="success",
            is_empty=False,
            rag_metadata={"key": "value"},
            vlm_context="VLM text",
        )

        assert output.rag_metadata == {"key": "value"}
        assert output.vlm_context == "VLM text"


class TestFormatterRegistry:
    """Test formatter registry functions."""

    def test_register_formatter_decorator(self):
        """Test registering a formatter with decorator."""
        # Clear any existing test formatter
        FORMATTER_REGISTRY.pop("test_processor", None)

        @register_formatter("test_processor")
        def test_formatter(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput(
                summary_line="TEST",
                content_text="",
                detail_line="",
                is_empty=False,
            )

        # Verify registration
        assert "test_processor" in FORMATTER_REGISTRY
        assert FORMATTER_REGISTRY["test_processor"] == test_formatter

        # Cleanup
        FORMATTER_REGISTRY.pop("test_processor", None)

    def test_get_formatter_existing(self):
        """Test getting an existing formatter."""

        # Register a test formatter
        @register_formatter("test_existing")
        def test_formatter(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput(
                summary_line="EXISTING",
                content_text="",
                detail_line="",
                is_empty=False,
            )

        formatter = get_formatter("test_existing")
        assert formatter == test_formatter

        # Cleanup
        FORMATTER_REGISTRY.pop("test_existing", None)

    def test_get_formatter_missing_returns_default(self):
        """Test getting formatter for unknown processor returns default."""
        formatter = get_formatter("nonexistent_processor_xyz")
        assert formatter == default_formatter

    def test_default_formatter_success(self):
        """Test default formatter with successful result."""
        result = ProcessorResult(
            processor_name="unknown",
            video_id="test_123",
            success=True,
            data={"key": "value"},
        )

        output = default_formatter(result)

        assert "UNKNOWN" in output.summary_line
        assert "ok" in output.summary_line
        assert output.detail_line == "success"
        assert output.is_empty is False

    def test_default_formatter_failure(self):
        """Test default formatter with failed result."""
        result = ProcessorResult(
            processor_name="unknown",
            video_id="test_123",
            success=False,
            error="Test error",
        )

        output = default_formatter(result)

        assert "UNKNOWN" in output.summary_line
        assert "failed" in output.summary_line
        assert "Test error" in output.detail_line
        assert output.is_empty is True

    def test_formatter_returns_formatted_output(self):
        """Test that registered formatter returns FormattedOutput."""

        @register_formatter("test_return_type")
        def test_formatter(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput(
                summary_line="TEST: ok",
                content_text="Content",
                detail_line="success",
                is_empty=False,
                rag_metadata={"test": True},
                vlm_context="Test context",
            )

        result = ProcessorResult(
            processor_name="test_return_type",
            video_id="test_123",
            success=True,
            data={},
        )

        formatter = get_formatter("test_return_type")
        output = formatter(result)

        assert isinstance(output, FormattedOutput)
        assert output.summary_line == "TEST: ok"
        assert output.rag_metadata == {"test": True}
        assert output.vlm_context == "Test context"

        # Cleanup
        FORMATTER_REGISTRY.pop("test_return_type", None)

    def test_multiple_formatters_coexist(self):
        """Test registering multiple formatters."""

        @register_formatter("formatter_a")
        def formatter_a(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput("A", "", "", False)

        @register_formatter("formatter_b")
        def formatter_b(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput("B", "", "", False)

        assert get_formatter("formatter_a") == formatter_a
        assert get_formatter("formatter_b") == formatter_b

        # Cleanup
        FORMATTER_REGISTRY.pop("formatter_a", None)
        FORMATTER_REGISTRY.pop("formatter_b", None)

    def test_formatter_can_be_replaced(self):
        """Test that registering same name replaces formatter."""

        @register_formatter("replaceable")
        def formatter_v1(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput("V1", "", "", False)

        @register_formatter("replaceable")
        def formatter_v2(result: ProcessorResult) -> FormattedOutput:
            return FormattedOutput("V2", "", "", False)

        # Should have latest version
        assert get_formatter("replaceable") == formatter_v2

        # Cleanup
        FORMATTER_REGISTRY.pop("replaceable", None)
