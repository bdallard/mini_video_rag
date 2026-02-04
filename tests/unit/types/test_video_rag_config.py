"""Minimal tests for config loading utilities."""

import pytest
from pathlib import Path
from mini_videorag.utils.config_loader import (
    load_video_rag_config,
    get_processor_config,
    get_video_rag_config,
    create_processor_factory_from_config,
    create_pipeline_from_config,
)


@pytest.fixture
def config_path():
    """Return path to video_rag_config.example.yml file."""
    root_dir = Path(__file__).parent.parent.parent.parent
    config_file = root_dir / "config" / "video_rag_config.example.yml"
    if not config_file.exists():
        pytest.skip(f"Config file not found: {config_file}")
    return str(config_file)


@pytest.mark.unit
class TestConfigLoader:
    """Test config loader utilities."""

    def test_load_config(self, config_path):
        """Test loading configuration from file."""
        config = load_video_rag_config(config_path)

        assert isinstance(config, dict)
        assert "processors" in config
        assert "video_rag" in config

    def test_get_processor_config(self, config_path):
        """Test extracting processor configuration."""
        config = load_video_rag_config(config_path)

        ocr_config = get_processor_config(config, "ocr")
        assert isinstance(ocr_config, dict)
        assert "provider" in ocr_config

    def test_get_processor_config_nonexistent(self, config_path):
        """Test getting config for nonexistent processor."""
        config = load_video_rag_config(config_path)
        nonexistent = get_processor_config(config, "nonexistent_processor")
        assert nonexistent == {}

    def test_get_video_rag_config(self, config_path):
        """Test extracting VideoRAG configuration and chunking parameters."""
        config = load_video_rag_config(config_path)
        rag_config = get_video_rag_config(config)

        # Verify basic structure
        assert isinstance(rag_config, dict)

        # Verify chunking parameters exist
        assert "chunk_size" in rag_config
        assert "chunk_overlap" in rag_config

        # Verify they are integers
        assert isinstance(rag_config["chunk_size"], int)
        assert isinstance(rag_config["chunk_overlap"], int)

        # Verify reasonable values
        assert rag_config["chunk_size"] > 0
        assert rag_config["chunk_overlap"] >= 0
        assert rag_config["chunk_overlap"] < rag_config["chunk_size"]

    def test_get_video_rag_config_missing_section(self):
        """Test getting config when section is missing."""
        config = {"processors": {}}
        rag_config = get_video_rag_config(config)
        assert rag_config == {}

    def test_create_processor_factory_from_config(self, config_path):
        """Test creating ProcessorFactory from config."""
        config = load_video_rag_config(config_path)
        factory = create_processor_factory_from_config(config)

        assert factory is not None
        from mini_videorag.processors import ProcessorFactory

        assert isinstance(factory, ProcessorFactory)

    def test_create_pipeline_from_config(self, config_path):
        """Test creating ProcessorPipeline from config."""
        config = load_video_rag_config(config_path)
        pipeline = create_pipeline_from_config(config)

        assert pipeline is not None
        from mini_videorag.core.pipeline import ProcessorPipeline

        assert isinstance(pipeline, ProcessorPipeline)
