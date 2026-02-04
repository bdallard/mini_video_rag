"""Integration test fixtures - tests with real dependencies (processors, DB, etc)."""

import pytest
from pathlib import Path
from mini_videorag.core.video_rag_session import VideoRAGSession


@pytest.fixture
def real_test_video_path():
    """Return path to real test video file for integration tests."""
    video_path = Path(__file__).parent.parent / "data" / "test_subtitle_person_foods.mp4"
    if not video_path.exists():
        pytest.skip(f"Test video not found: {video_path}")
    return str(video_path)


@pytest.fixture
def video_rag_session(mock_pipeline):
    """Pre-configured VideoRAG session for integration tests."""
    session = VideoRAGSession(pipeline=mock_pipeline, enable_subtitle_check=False)
    return session


@pytest.fixture
def initialized_session(video_rag_session, test_video_path, resource_paths):
    """Initialized and ready VideoRAG session."""
    video_rag_session.initialize(video_path=test_video_path, **resource_paths, num_frames=5)
    yield video_rag_session
    video_rag_session.cleanup()
