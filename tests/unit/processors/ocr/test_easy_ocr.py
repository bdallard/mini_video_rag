"""Minimal tests for EasyOCR processor."""

import pytest
from mini_videorag.processors.ocr.easy_ocr import EasyOCRProcessor
from mini_videorag.processors.ocr.text_utils import (
    normalize_text,
    clean_and_tokenize,
    filter_ocr_tokens,
    detect_language,
)


@pytest.mark.unit
class TestTextProcessing:
    """Test text processing utility functions."""

    def test_normalize_text(self):
        """Test text normalization."""
        assert normalize_text("HELLO WORLD") == "hello world", "Should convert to lowercase"
        assert normalize_text("café") == "cafe", "Should remove accents"

    def test_clean_and_tokenize(self):
        """Test tokenization."""
        tokens = clean_and_tokenize("Hello World Test")
        assert tokens == [
            "hello",
            "world",
            "test",
        ], f"Expected ['hello', 'world', 'test'], got {tokens}"

    def test_filter_ocr_tokens(self):
        """Test token filtering."""
        tokens = ["hello", "a", "world", "the", "test"]
        result = filter_ocr_tokens(tokens, "en")
        assert "a" not in result, "Stop words like 'a' should be filtered out"
        assert "the" not in result, "Stop words like 'the' should be filtered out"
        assert "hello" in result, "Content words like 'hello' should be kept"

    def test_detect_language(self):
        """Test language detection."""
        text = "This is a long English text for detection"
        lang = detect_language(text)
        assert lang == "en", f"Expected language 'en' for English text, got '{lang}'"

        # Short text returns None
        assert detect_language("Hi") is None, "Short text should return None (unreliable detection)"


@pytest.mark.unit
class TestEasyOCRProcessor:
    """Test EasyOCR processor class."""

    def test_invalid_video_path(self):
        """Test process with invalid video path."""
        processor = EasyOCRProcessor()
        result = processor.process(
            video_path="/nonexistent/video.mp4", video_id="test_video", num_frames=1
        )
        assert (
            result.success is False
        ), f"Process should fail with invalid path, got success={result.success}"
        assert result.error is not None, "Error message should be set for invalid video path"
