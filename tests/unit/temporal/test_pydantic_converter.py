"""Unit tests for Pydantic converter."""

import pytest
from pydantic import BaseModel

from mini_videorag.temporal.converters import (
    PydanticJSONPayloadConverter,
    PydanticPayloadConverter,
    pydantic_data_converter,
)
from mini_videorag.core.processor import ProcessorResult
from mini_videorag.types.temporal import WorkflowProgress, WorkflowResult


class SampleModel(BaseModel):
    """Sample Pydantic model for testing."""

    name: str
    value: int


@pytest.mark.unit
class TestPydanticConverter:
    """Test suite for Pydantic converter."""

    def test_pydantic_json_converter_initialization(self):
        """Test PydanticJSONPayloadConverter can be initialized."""
        converter = PydanticJSONPayloadConverter()
        assert converter is not None
        assert converter.encoding == "json/plain"

    def test_pydantic_payload_converter_initialization(self):
        """Test PydanticPayloadConverter can be initialized."""
        converter = PydanticPayloadConverter()
        assert converter is not None

    def test_data_converter_available(self):
        """Test pydantic_data_converter is available."""
        assert pydantic_data_converter is not None
        assert pydantic_data_converter.payload_converter_class == PydanticPayloadConverter

    def test_serialize_simple_pydantic_model(self):
        """Test serialization of simple Pydantic model."""
        converter = PydanticJSONPayloadConverter()
        model = SampleModel(name="test", value=42)

        payload = converter.to_payload(model)

        assert payload is not None
        assert b"json/plain" in payload.metadata.get("encoding", b"")
        assert b'"name":"test"' in payload.data
        assert b'"value":42' in payload.data

    def test_serialize_processor_result(self):
        """Test serialization of ProcessorResult."""
        converter = PydanticJSONPayloadConverter()
        result = ProcessorResult(
            processor_name="test_processor",
            video_id="video_123",
            success=True,
            data={"key": "value"},
            metadata={"count": 42},
        )

        payload = converter.to_payload(result)

        assert payload is not None
        assert b'"processor_name":"test_processor"' in payload.data
        assert b'"video_id":"video_123"' in payload.data
        assert b'"success":true' in payload.data

    def test_serialize_workflow_progress(self):
        """Test serialization of WorkflowProgress."""
        converter = PydanticJSONPayloadConverter()
        progress = WorkflowProgress(
            total_processors=10,
            completed_processors=5,
            current_processor="ocr",
            progress_pct=50.0,
            completed_processor_names=["transcription", "frame_extraction"],
        )

        payload = converter.to_payload(progress)

        assert payload is not None
        assert b'"total_processors":10' in payload.data
        assert b'"completed_processors":5' in payload.data
        assert b'"progress_pct":50.0' in payload.data

    def test_serialize_workflow_result(self):
        """Test serialization of WorkflowResult with ProcessorResults."""
        converter = PydanticJSONPayloadConverter()
        result = WorkflowResult(
            video_id="video_123",
            results={
                "transcription": ProcessorResult(
                    processor_name="transcription",
                    video_id="video_123",
                    success=True,
                ),
                "ocr": ProcessorResult(
                    processor_name="ocr",
                    video_id="video_123",
                    success=False,
                    error="OCR failed",
                ),
            },
            total_processors=2,
            completed_processors=2,
        )

        payload = converter.to_payload(result)

        assert payload is not None
        assert b'"video_id":"video_123"' in payload.data
        assert b'"transcription"' in payload.data
        assert b'"ocr"' in payload.data
        assert b'"total_processors":2' in payload.data

    def test_serialize_dict_with_primitives(self):
        """Test serialization of plain dict (backward compatibility)."""
        converter = PydanticJSONPayloadConverter()
        data = {"key": "value", "count": 42, "flag": True}

        payload = converter.to_payload(data)

        assert payload is not None
        assert b'"key":"value"' in payload.data
        assert b'"count":42' in payload.data
        assert b'"flag":true' in payload.data

    def test_serialize_nested_pydantic_models(self):
        """Test serialization of nested Pydantic models."""
        converter = PydanticJSONPayloadConverter()
        result = WorkflowResult(
            video_id="video_123",
            results={
                "test": ProcessorResult(
                    processor_name="test",
                    video_id="video_123",
                    success=True,
                    data={"nested": {"key": "value"}},
                )
            },
            total_processors=1,
            completed_processors=1,
        )

        payload = converter.to_payload(result)

        assert payload is not None
        # Verify nested structure is preserved
        assert b'"nested"' in payload.data
        assert b'"key":"value"' in payload.data
