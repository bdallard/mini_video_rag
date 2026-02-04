"""Tests for music_detection formatter."""

import pytest


class TestMusicDetectionFormatter:
    """Test music_detection formatter."""

    def test_music_with_track_and_artist(self):
        """Test formatting with music detected (track + artist)."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.music_detection.formatter import (
            format_music_detection,
        )

        result = ProcessorResult(
            processor_name="music_detection",
            video_id="test_123",
            success=True,
            data={
                "has_music": True,
                "track_title": "Bohemian Rhapsody",
                "artist": "Queen",
                "album": "A Night at the Opera",
            },
        )

        output = format_music_detection(result)

        assert "Bohemian Rhapsody - Queen" in output.summary_line
        assert "Track: Bohemian Rhapsody" in output.content_text
        assert "Artist: Queen" in output.content_text
        assert output.is_empty is False
        assert output.rag_metadata["audio_has_music"] is True
        assert output.rag_metadata["audio_music_track"] == "Bohemian Rhapsody"
        assert "Bohemian Rhapsody" in output.vlm_context

    def test_music_without_artist(self):
        """Test formatting with music detected (track only)."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.music_detection.formatter import (
            format_music_detection,
        )

        result = ProcessorResult(
            processor_name="music_detection",
            video_id="test_123",
            success=True,
            data={"has_music": True, "track_title": "Unknown Song"},
        )

        output = format_music_detection(result)

        assert "Unknown Song" in output.summary_line
        assert "Queen" not in output.summary_line
        assert output.rag_metadata["audio_music_artist"] == ""

    def test_music_without_track_info(self):
        """Test formatting with music detected but no track info."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.music_detection.formatter import (
            format_music_detection,
        )

        result = ProcessorResult(
            processor_name="music_detection",
            video_id="test_123",
            success=True,
            data={"has_music": True},
        )

        output = format_music_detection(result)

        assert "unknown track" in output.summary_line
        assert output.rag_metadata["audio_has_music"] is True

    def test_with_additional_metadata(self):
        """Test formatting with additional music metadata."""
        from mini_videorag.core.processor import ProcessorResult
        from mini_videorag.processors.music_detection.formatter import (
            format_music_detection,
        )

        result = ProcessorResult(
            processor_name="music_detection",
            video_id="test_123",
            success=True,
            data={
                "has_music": True,
                "music_track": "Bohemian Rhapsody",
                "music_artist": "Queen",
                "album": "A Night at the Opera",
                "genre": "Rock",
                "year": "1975",
            },
            metadata={"sample_duration": 10},
        )

        output = format_music_detection(result)

        assert "Album: A Night at the Opera" in output.content_text
        assert "Genre: Rock" in output.content_text
        assert "Year: 1975" in output.content_text
        assert "sample_duration=10s" in output.detail_line
