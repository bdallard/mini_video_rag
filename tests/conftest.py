"""Global pytest configuration and shared fixtures for all test types."""

import os
import pytest


def pytest_configure(config):
    """Configure pytest with custom markers."""
    config.addinivalue_line("markers", "slow: mark test as slow running")
    config.addinivalue_line(
        "markers",
        "integration: mark test as integration test (requires real processors)",
    )
    config.addinivalue_line(
        "markers",
        "requires_download: mark test as requiring model downloads",
    )


# ============================================================================
# Global Fixtures (available to all tests)
# ============================================================================


@pytest.fixture
def test_video_path(tmp_path):
    """Create a dummy test video file (standard across all tests)."""
    video_file = tmp_path / "test_video.mp4"
    video_file.write_bytes(b"fake video content")
    return str(video_file)


@pytest.fixture
def resource_paths(tmp_path):
    """Create temporary resource paths for VideoRAG tests."""
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()

    return {
        "frames_dir": str(frames_dir),
        "lance_db_text_path": str(tmp_path / "lance_text"),
        "lance_db_image_path": str(tmp_path / "lance_image"),
    }


@pytest.fixture
def openai_api_key():
    """Check that OPENAI_API_KEY is available."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set")
    return api_key
