"""Tests for config_loader utilities."""

import pytest
import tempfile
import os
from pathlib import Path


@pytest.mark.unit
class TestLoadVideoRAGConfig:
    """Test load_video_rag_config function."""

    def test_load_with_explicit_path(self):
        """Test loading config with explicit path."""
        from mini_videorag.utils.config_loader import load_video_rag_config

        # Use actual config file from config/ folder
        config_path = (
            Path(__file__).parent.parent.parent.parent / "config" / "video_rag_config.example.yml"
        )

        if config_path.exists():
            config = load_video_rag_config(str(config_path))
            assert isinstance(config, dict)
            assert "processors" in config or "video_rag" in config

    def test_load_missing_file_raises_error(self):
        """Test that missing config file raises FileNotFoundError."""
        from mini_videorag.utils.config_loader import load_video_rag_config

        with pytest.raises(FileNotFoundError):
            load_video_rag_config("/nonexistent/path/config.yml")

    def test_load_invalid_yaml_raises_error(self):
        """Test that invalid YAML raises error."""
        from mini_videorag.utils.config_loader import load_video_rag_config
        import yaml

        # Create temp file with invalid YAML
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write("invalid: yaml: content: [unclosed")
            temp_path = f.name

        try:
            with pytest.raises(yaml.YAMLError):
                load_video_rag_config(temp_path)
        finally:
            os.unlink(temp_path)

    def test_create_pipeline_from_config(self):
        """Test creating pipeline from config."""
        from mini_videorag.utils.config_loader import create_pipeline_from_config

        # Minimal config
        config = {
            "processors": {"transcription": {"provider": "openai_whisper"}},
            "workflow": {"transcription": {"depends_on": [], "enabled": True}},
        }

        pipeline = create_pipeline_from_config(config)

        assert pipeline is not None
        assert hasattr(pipeline, "run_all")

    def test_load_with_missing_sections(self):
        """Test loading config with missing optional sections."""
        from mini_videorag.utils.config_loader import load_video_rag_config

        # Create temp file with minimal config (missing optional sections)
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yml", delete=False) as f:
            f.write("processors:\n  transcription:\n    provider: openai_whisper\n")
            temp_path = f.name

        try:
            config = load_video_rag_config(temp_path)
            assert isinstance(config, dict)
            assert "processors" in config
        finally:
            os.unlink(temp_path)

    def test_default_config_path(self):
        """Test loading with default config path."""
        from mini_videorag.utils.config_loader import load_video_rag_config

        # This tests the default path resolution logic
        # Should either find the config or raise FileNotFoundError
        try:
            config = load_video_rag_config()
            assert isinstance(config, dict)
        except FileNotFoundError:
            # Expected if default config doesn't exist
            pass


@pytest.mark.unit
class TestCustomProcessorsYAML:
    """Test YAML-based custom processor registration."""

    def test_register_custom_processors_from_yaml(self):
        """Test registering custom processors from YAML config."""
        from mini_videorag.utils.config_loader import create_processor_factory_from_config

        config = {
            "processors": {},
            "custom_processors": [
                {
                    "processor_type": "custom_type",
                    "provider": "custom_provider",
                    "class_path": "mini_videorag.processors.ocr:EasyOCRProcessor",
                    "default": True,
                }
            ],
        }

        factory = create_processor_factory_from_config(config)

        # Verify custom processor is registered
        assert "custom_type" in factory.get_available_processor_types()
        assert "custom_provider" in factory.get_available_providers("custom_type")
        assert factory.get_default_provider("custom_type") == "custom_provider"

    def test_register_multiple_custom_processors(self):
        """Test registering multiple custom processors."""
        from mini_videorag.utils.config_loader import create_processor_factory_from_config

        config = {
            "processors": {},
            "custom_processors": [
                {
                    "processor_type": "type1",
                    "provider": "provider1",
                    "class_path": "mini_videorag.processors.ocr:EasyOCRProcessor",
                    "default": True,
                },
                {
                    "processor_type": "type2",
                    "provider": "provider2",
                    "class_path": "mini_videorag.processors.ocr:EasyOCRProcessor",
                    "default": False,
                },
            ],
        }

        factory = create_processor_factory_from_config(config)

        assert "type1" in factory.get_available_processor_types()
        assert "type2" in factory.get_available_processor_types()
        assert factory.get_default_provider("type1") == "provider1"
        assert factory.get_default_provider("type2") != "provider2"  # default=False

    def test_skip_invalid_custom_processor_config(self):
        """Test that invalid custom processor configs are skipped."""
        from mini_videorag.utils.config_loader import create_processor_factory_from_config

        config = {
            "processors": {},
            "custom_processors": [
                {
                    "processor_type": "valid_type",
                    "provider": "valid_provider",
                    "class_path": "mini_videorag.processors.ocr:EasyOCRProcessor",
                },
                {
                    # Missing required fields
                    "processor_type": "invalid_type",
                },
            ],
        }

        factory = create_processor_factory_from_config(config)

        # Valid processor registered
        assert "valid_type" in factory.get_available_processor_types()
        # Invalid processor skipped
        assert "invalid_type" not in factory.get_available_processor_types()

    def test_custom_processors_with_pipeline(self):
        """Test custom processors work in pipeline creation."""
        from mini_videorag.utils.config_loader import create_pipeline_from_config

        config = {
            "processors": {},
            "custom_processors": [
                {
                    "processor_type": "test_custom",
                    "provider": "test_provider",
                    "class_path": "mini_videorag.processors.ocr:EasyOCRProcessor",
                    "default": True,
                }
            ],
            "workflow": {"test_custom": {"depends_on": [], "enabled": True}},
        }

        pipeline = create_pipeline_from_config(config)

        assert pipeline is not None
        assert "test_custom" in pipeline.processor_factory.get_available_processor_types()

    def test_no_custom_processors_section(self):
        """Test that missing custom_processors section doesn't break anything."""
        from mini_videorag.utils.config_loader import create_processor_factory_from_config

        config = {"processors": {}}

        factory = create_processor_factory_from_config(config)

        # Should work without custom_processors
        assert factory is not None

    def test_empty_custom_processors_list(self):
        """Test that empty custom_processors list is handled."""
        from mini_videorag.utils.config_loader import create_processor_factory_from_config

        config = {"processors": {}, "custom_processors": []}

        factory = create_processor_factory_from_config(config)

        # Should work with empty list
        assert factory is not None
