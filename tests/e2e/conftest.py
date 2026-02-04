"""E2E test fixtures - end-to-end workflow tests with full stack."""

import pytest
from pathlib import Path


@pytest.fixture(scope="session", autouse=True)
def _setup_e2e_logging():
    """Initialize file logging for E2E tests using tests/test_config.yml."""
    config_path = Path(__file__).parent.parent / "test_config.yml"
    if not config_path.exists():
        return

    from mini_videorag.utils.config_loader import load_video_rag_config
    from mini_videorag.utils.logger import setup_logger

    config = load_video_rag_config(str(config_path))
    setup_logger(config=config)


@pytest.fixture
def real_test_video_path():
    """Return path to real test video file for E2E tests."""
    video_path = Path(__file__).parent.parent / "data" / "test_subtitle_person_foods.mp4"
    if not video_path.exists():
        pytest.skip(f"Test video not found: {video_path}")
    return str(video_path)


@pytest.fixture
def test_config_path():
    """Return path to test configuration file."""
    config_path = Path(__file__).parent.parent / "test_config.yml"
    if not config_path.exists():
        pytest.skip(f"Test config not found: {config_path}")
    return str(config_path)
