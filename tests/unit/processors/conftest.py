"""Shared fixtures and parameterized tests for processor tests."""

import pytest


# ============================================================================
# PHASE 3: Parameterized Processor Tests (reduce duplication)
# ============================================================================

# Processor configurations for parameterized tests
# Format: (processor_name, provider, class_path, requires_audio, requires_video)
PROCESSOR_TEST_CONFIGS = [
    (
        "ocr",
        "easyocr",
        "mini_videorag.processors.ocr.easy_ocr.EasyOCRProcessor",
        False,
        True,
    ),
    (
        "transcription",
        "openai_whisper",
        "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor",
        True,
        False,
    ),
    (
        "transcription",
        "hf_whisper",
        "mini_videorag.processors.transcription.hf_whisper.HFWhisperProcessor",
        True,
        False,
    ),
    (
        "person_detection",
        "yolo",
        "mini_videorag.processors.person_detection.yolo_detection.YOLOPersonDetectionProcessor",
        False,
        True,
    ),
    (
        "object_detection",
        "yolo",
        "mini_videorag.processors.object_detection.yolo_object_detection.YOLOObjectDetectionProcessor",
        False,
        True,
    ),
    (
        "brand_detection",
        "hf",
        "mini_videorag.processors.brand_detection.hf_brand_detection.HFBrandDetectionProcessor",
        False,
        True,
    ),
    (
        "content_safety",
        "hf",
        "mini_videorag.processors.content_safety.hf_content_safety.HFContentSafetyProcessor",
        False,
        True,
    ),
    (
        "music_detection",
        "shazam",
        "mini_videorag.processors.music_detection.shazam_music_detection.ShazamMusicDetectionProcessor",
        True,
        False,
    ),
    (
        "subtitle_check",
        "ngram",
        "mini_videorag.processors.subtitle_check.ngram_matcher.NgramSubtitleCheckProcessor",
        False,
        True,
    ),
    (
        "frame_extraction",
        "opencv",
        "mini_videorag.processors.frame_extraction.opencv_extractor.OpenCVFrameExtractor",
        False,
        True,
    ),
]


@pytest.mark.parametrize(
    "processor_name,provider,class_path,requires_audio,requires_video",
    PROCESSOR_TEST_CONFIGS,
    ids=[f"{name}-{prov}" for name, prov, _, _, _ in PROCESSOR_TEST_CONFIGS],
)
def test_processor_interface_compliance(
    processor_name, provider, class_path, requires_audio, requires_video
):
    """Test all processors implement base interface correctly."""
    # Dynamically import processor class
    module_path, class_name = class_path.rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_path)
    processor_class = getattr(module, class_name)

    # Instantiate processor
    processor = processor_class()

    # Verify interface compliance
    assert (
        processor.name == processor_name
    ), f"Expected name '{processor_name}', got '{processor.name}'"
    assert (
        processor.provider == provider
    ), f"Expected provider '{provider}', got '{processor.provider}'"
    assert (
        processor.requires_audio == requires_audio
    ), f"Expected requires_audio={requires_audio}, got {processor.requires_audio}"
    assert (
        processor.requires_video == requires_video
    ), f"Expected requires_video={requires_video}, got {processor.requires_video}"


@pytest.mark.parametrize(
    "processor_name,provider,class_path,_,__",
    PROCESSOR_TEST_CONFIGS,
    ids=[f"{name}-{prov}" for name, prov, _, _, _ in PROCESSOR_TEST_CONFIGS],
)
def test_processor_invalid_video_path(processor_name, provider, class_path, _, __):
    """Test all processors handle invalid video paths correctly."""
    # Dynamically import processor class
    module_path, class_name = class_path.rsplit(".", 1)
    import importlib

    module = importlib.import_module(module_path)
    processor_class = getattr(module, class_name)

    # Instantiate processor
    processor = processor_class()

    # Test with invalid path
    result = processor.process(video_path="/nonexistent/video.mp4", video_id="test_video")

    # Should fail gracefully
    assert (
        result.success is False
    ), f"Processor should fail with invalid path, got success={result.success}"
    assert result.error is not None, "Processor should return error message for invalid path"
