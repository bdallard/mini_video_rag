"""Tests for output manager and formatters."""

import json
import os
import tempfile
from pathlib import Path

import pytest

from mini_videorag.core.processor import ProcessorResult, TimeSegment
from mini_videorag.core.pipeline import PipelineResult
from mini_videorag.utils.output_manager import OutputManager
from mini_videorag.core.formatters import get_formatter, load_all_formatters


@pytest.fixture
def temp_output_dir():
    """Create temporary output directory."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def output_manager(temp_output_dir):
    """Create output manager for testing."""
    config = {
        "outputs": {
            "enabled": True,
            "base_dir": temp_output_dir,
            "save_images": True,
            "generate_markdown": True,
        }
    }
    return OutputManager(config)


@pytest.mark.unit
def test_output_manager_disabled():
    """Test that output manager respects enabled flag."""
    config = {"outputs": {"enabled": False}}
    manager = OutputManager(config)
    assert not manager.enabled

    output_dir = manager.create_output_directory("test_video")
    assert output_dir == ""


@pytest.mark.unit
def test_create_output_directory(output_manager):
    """Test creating output directory structure."""
    output_dir = output_manager.create_output_directory("test_video_123", "20241215_120000")

    assert os.path.exists(output_dir)
    assert "test_video_123_20241215_120000" in output_dir
    assert os.path.exists(os.path.join(output_dir, "processors"))
    assert os.path.exists(os.path.join(output_dir, "video_rag", "questions"))


@pytest.mark.unit
def test_save_processor_result(output_manager):
    """Test saving processor result."""
    output_dir = output_manager.create_output_directory("test_video")

    result = ProcessorResult(
        processor_name="transcription",
        video_id="test_video",
        success=True,
        data={
            "original_transcript": "Hello world",
            "english_transcript": "Hello world",
            "detected_language": "en",
        },
        metadata={"duration": 10.5},
    )

    output_manager.save_processor_result("transcription", result, output_dir)

    # Check files were created
    proc_dir = os.path.join(output_dir, "processors", "transcription")
    assert os.path.exists(os.path.join(proc_dir, "result.json"))
    assert os.path.exists(os.path.join(proc_dir, "summary.txt"))
    assert os.path.exists(os.path.join(proc_dir, "content.txt"))

    # Verify JSON content
    with open(os.path.join(proc_dir, "result.json")) as f:
        saved_data = json.load(f)
        assert saved_data["success"] is True
        assert saved_data["data"]["english_transcript"] == "Hello world"


@pytest.mark.unit
def test_save_failed_processor_result(output_manager):
    """Test saving failed processor result."""
    output_dir = output_manager.create_output_directory("test_video")

    result = ProcessorResult(
        processor_name="ocr",
        video_id="test_video",
        success=False,
        error="VideoLoadError: File not found",
    )

    output_manager.save_processor_result("ocr", result, output_dir)

    # Check files were created
    proc_dir = os.path.join(output_dir, "processors", "ocr")
    assert os.path.exists(os.path.join(proc_dir, "result.json"))
    assert os.path.exists(os.path.join(proc_dir, "summary.txt"))

    # Verify error is saved
    with open(os.path.join(proc_dir, "result.json")) as f:
        saved_data = json.load(f)
        assert saved_data["success"] is False
        assert "File not found" in saved_data["error"]


@pytest.mark.unit
def test_save_pipeline_result(output_manager):
    """Test saving complete pipeline result."""
    output_dir = output_manager.create_output_directory("test_video")

    pipeline_result = PipelineResult(video_id="test_video")
    pipeline_result.results["transcription"] = ProcessorResult(
        processor_name="transcription",
        video_id="test_video",
        success=True,
        data={"english_transcript": "Test"},
    )
    pipeline_result.results["ocr"] = ProcessorResult(
        processor_name="ocr", video_id="test_video", success=False, error="Failed"
    )

    output_manager.save_pipeline_result(pipeline_result, output_dir)

    # Check pipeline result file
    assert os.path.exists(os.path.join(output_dir, "pipeline_results.json"))
    assert os.path.exists(os.path.join(output_dir, "metadata.json"))

    # Verify metadata
    with open(os.path.join(output_dir, "metadata.json")) as f:
        metadata = json.load(f)
        assert metadata["total_processors"] == 2
        assert metadata["successful"] == 1
        assert metadata["failed"] == 1


@pytest.mark.unit
def test_generate_markdown_report(output_manager):
    """Test markdown report generation."""
    output_dir = output_manager.create_output_directory("test_video")

    pipeline_result = PipelineResult(video_id="test_video")
    pipeline_result.results["transcription"] = ProcessorResult(
        processor_name="transcription",
        video_id="test_video",
        success=True,
        data={"english_transcript": "Hello world", "detected_language": "en"},
    )

    output_manager.generate_markdown_report(pipeline_result, output_dir)

    report_path = os.path.join(output_dir, "index.md")
    assert os.path.exists(report_path)

    # Verify report content
    with open(report_path) as f:
        content = f.read()
        assert "Video Analysis Report" in content
        assert "test_video" in content
        assert "transcription" in content


@pytest.mark.unit
def test_formatters_registered():
    """Test that all formatters are registered."""
    load_all_formatters()

    # Test getting formatters for known processors
    processors = [
        "transcription",
        "ocr",
        "brand_detection",
        "music_detection",
        "person_detection",
        "object_detection",
        "content_safety",
        "frame_extraction",
        "subtitle_check",
    ]

    for proc_name in processors:
        formatter = get_formatter(proc_name)
        assert formatter is not None

        # Test with dummy result
        result = ProcessorResult(processor_name=proc_name, video_id="test", success=True, data={})
        formatted = formatter(result)
        assert formatted is not None
        assert formatted.summary_line
        assert formatted.detail_line


@pytest.mark.unit
def test_transcription_formatter():
    """Test transcription formatter specifically."""
    load_all_formatters()
    formatter = get_formatter("transcription")

    result = ProcessorResult(
        processor_name="transcription",
        video_id="test",
        success=True,
        data={
            "original_transcript": "Bonjour le monde",
            "english_transcript": "Hello world",
            "detected_language": "fr",
        },
        metadata={"duration": 5.0},
    )

    formatted = formatter(result)
    assert "TRANSCRIPTION" in formatted.summary_line
    assert "fr" in formatted.summary_line
    assert "Hello world" in formatted.content_text
    assert "language=fr" in formatted.detail_line
    assert not formatted.is_empty


@pytest.mark.unit
def test_brand_detection_formatter():
    """Test brand detection formatter."""
    load_all_formatters()
    formatter = get_formatter("brand_detection")

    result = ProcessorResult(
        processor_name="brand_detection",
        video_id="test",
        success=True,
        data={
            "brands_detected": ["google", "microsoft"],
            "brand_counts": {"google": 5, "microsoft": 3},
            "frames_analyzed": 10,
        },
        metadata={"confidence_threshold": 0.3},
    )

    formatted = formatter(result)
    assert "BRANDS" in formatted.summary_line
    assert "google" in formatted.summary_line
    assert "microsoft" in formatted.summary_line
    assert "confidence_threshold=0.3" in formatted.detail_line
    assert not formatted.is_empty


@pytest.mark.unit
def test_save_video_rag_question(output_manager):
    """Test saving VideoRAG Q&A."""
    output_dir = output_manager.create_output_directory("test_video")

    output_manager.save_video_rag_question(
        question="Does this video have subtitles?",
        answer={"answer": "yes", "confidence_score": 0.95},
        output_dir=output_dir,
        question_num=1,
    )

    qa_path = os.path.join(output_dir, "video_rag", "questions", "question_1.json")
    assert os.path.exists(qa_path)

    with open(qa_path) as f:
        qa_data = json.load(f)
        assert qa_data["question"] == "Does this video have subtitles?"
        assert qa_data["answer"]["answer"] == "yes"
        assert "timestamp" in qa_data
