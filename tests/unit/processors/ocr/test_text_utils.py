"""Tests for shared text processing utilities (no heavy ML dependencies)."""

import pytest
from mini_videorag.processors.ocr.text_utils import (
    normalize_text,
    clean_and_tokenize,
    filter_ocr_tokens,
    fix_suspicious_tokens,
    detect_language,
    SUPPORTED_LANGUAGES,
)


@pytest.mark.unit
class TestTextProcessing:
    """Test text processing utility functions."""

    def test_normalize_text(self):
        """Test text normalization."""
        assert normalize_text("HELLO WORLD") == "hello world", "Should convert to lowercase"
        assert normalize_text("café") == "cafe", "Should remove accents"
        assert normalize_text("it's") == "its", "Should remove apostrophes"
        # Punctuation is replaced with spaces (not removed completely)
        result = normalize_text("hello, world!")
        assert "hello" in result and "world" in result, "Should preserve words"

    def test_clean_and_tokenize(self):
        """Test tokenization."""
        tokens = clean_and_tokenize("Hello World Test")
        assert tokens == [
            "hello",
            "world",
            "test",
        ], f"Expected ['hello', 'world', 'test'], got {tokens}"

        # Test with punctuation
        tokens = clean_and_tokenize("Hello, World! Test?")
        assert tokens == ["hello", "world", "test"], "Should handle punctuation"

    def test_fix_suspicious_tokens(self):
        """Test suspicious token fixing with wordninja."""
        # Short tokens should not be split
        tokens = ["hello", "world"]
        result = fix_suspicious_tokens(tokens)
        assert result == ["hello", "world"], "Short tokens should not be split"

        # Long tokens should be split
        tokens = ["helloworldtest"]
        result = fix_suspicious_tokens(tokens)
        assert len(result) > 1, "Long tokens should be split into multiple words"
        # wordninja may not split perfectly but should attempt to split long strings
        assert result != ["helloworldtest"], "Should attempt to split long concatenated string"

    def test_filter_ocr_tokens(self):
        """Test token filtering."""
        tokens = ["hello", "a", "world", "the", "test"]
        result = filter_ocr_tokens(tokens, "en")
        assert "a" not in result, "Stop words like 'a' should be filtered out"
        assert "the" not in result, "Stop words like 'the' should be filtered out"
        assert "hello" in result, "Content words like 'hello' should be kept"

        # Test with unsupported language
        tokens = ["hello", "world", "test"]
        result = filter_ocr_tokens(tokens, "unsupported")
        assert (
            len(result) > 0
        ), "Should still filter short/non-alpha tokens for unsupported language"

    def test_filter_ocr_tokens_removes_short_tokens(self):
        """Test that short tokens are removed."""
        tokens = ["a", "ab", "abc", "test"]
        result = filter_ocr_tokens(tokens, "en")
        assert "a" not in result, "Single-letter tokens should be removed"
        assert "ab" not in result, "Two-letter tokens should be removed"
        assert (
            "abc" in result or "test" in result
        ), "Tokens > 2 chars should be kept (unless stopwords)"

    def test_filter_ocr_tokens_removes_non_alpha(self):
        """Test that non-alphabetic tokens are removed."""
        tokens = ["hello", "123", "world", "test123"]
        result = filter_ocr_tokens(tokens, "en")
        assert "123" not in result, "Numeric tokens should be removed"
        assert "test123" not in result, "Alphanumeric tokens should be removed"
        assert "hello" in result, "Pure alphabetic tokens should be kept"

    def test_detect_language(self):
        """Test language detection."""
        text = "This is a long English text for detection"
        lang = detect_language(text)
        assert lang == "en", f"Expected language 'en' for English text, got '{lang}'"

        # Short text returns None
        assert detect_language("Hi") is None, "Short text should return None (unreliable detection)"

        # Empty text returns None
        assert detect_language("") is None, "Empty text should return None"
        assert detect_language("   ") is None, "Whitespace-only text should return None"

    def test_supported_languages_constant(self):
        """Test that SUPPORTED_LANGUAGES is properly defined."""
        assert isinstance(SUPPORTED_LANGUAGES, dict), "Should be a dictionary"
        assert "en" in SUPPORTED_LANGUAGES, "Should include English"
        assert "fr" in SUPPORTED_LANGUAGES, "Should include French"
        assert "de" in SUPPORTED_LANGUAGES, "Should include German"
        assert "es" in SUPPORTED_LANGUAGES, "Should include Spanish"
        assert "it" in SUPPORTED_LANGUAGES, "Should include Italian"

        # Verify each language has stopwords
        for lang, stopwords in SUPPORTED_LANGUAGES.items():
            assert isinstance(stopwords, set), f"Stopwords for '{lang}' should be a set"
            assert len(stopwords) > 0, f"Stopwords for '{lang}' should not be empty"
