"""
Integration tests for VideoRAG with real processors.

WARNING: These tests require:
- OPENAI_API_KEY environment variable
- All ML dependencies installed (transformers, torch, easyocr, etc.)
- YOLO model downloaded into models/yolo11n.pt

Run with: pytest tests/test_video_rag_integration.py -v -m integration

These tests are SLOW and may fail due to dependency issues.
For fast tests, use test_video_rag_e2e.py instead.
"""

import os
import pytest
from pathlib import Path


@pytest.fixture
def test_video_path():
    """Return path to test video file."""
    video_path = Path(__file__).parent / "data" / "test_subtitle_person_foods.mp4"
    if not video_path.exists():
        pytest.skip(f"Test video not found: {video_path}")
    return str(video_path)


@pytest.fixture
def openai_client():
    """Create OpenAI client if API key is available."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        pytest.skip("OPENAI_API_KEY not set")

    from openai import OpenAI

    return OpenAI(api_key=api_key)


@pytest.fixture
def integration_config():
    """Load integration test config with real processors."""
    from mini_videorag.utils.config_loader import load_video_rag_config

    config = load_video_rag_config()

    # Override for testing
    config["outputs"]["enabled"] = True
    config["outputs"]["base_dir"] = "test_outputs"

    # Use fewer frames for faster tests
    if "processors" in config and "frame_extraction" in config["processors"]:
        config["processors"]["frame_extraction"]["num_frames"] = 3

    return config


@pytest.mark.integration
@pytest.mark.slow
class TestVideoRAGIntegration:
    """Integration tests with real processors."""

    @pytest.mark.skip(reason="May fail due to dependency issues - use for manual testing only")
    def test_full_pipeline_with_real_processors(
        self, test_video_path, integration_config, openai_client
    ):
        """Test full pipeline with real processors (may fail due to dependencies)."""
        from mini_videorag.utils.config_loader import create_pipeline_from_config
        from mini_videorag.core.video_rag import VideoRAG

        try:
            # Create pipeline with real processors
            pipeline = create_pipeline_from_config(integration_config, openai_client)

            # Run VideoRAG
            with VideoRAG.from_config(pipeline, config_dict=integration_config) as rag:
                metadata = rag.init(test_video_path, num_frames=3)

                # Verify results
                assert metadata is not None
                assert len(metadata.results) > 0

                # Ask a question
                answer = rag.ask("Does this video have subtitles?")
                assert answer is not None
                assert hasattr(answer, "answer")

        except ImportError as e:
            pytest.skip(f"Skipping due to missing dependencies: {e}")
        except Exception as e:
            pytest.fail(f"Integration test failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-m", "integration", "-s"])
