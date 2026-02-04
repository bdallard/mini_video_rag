"""Minimal tests for ProcessorFactory."""

import pytest
from mini_videorag.core.processor import BaseVideoProcessor, ProcessorResult


@pytest.mark.unit
class TestProcessorFactory:
    """Test ProcessorFactory basic functionality."""

    def test_create_processors_with_defaults(self):
        """Test creating processors with default providers."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        ocr = factory.create("ocr")
        music = factory.create("music_detection")
        person = factory.create("person_detection")
        object_det = factory.create("object_detection")

        assert ocr.provider == "easyocr"
        assert music.provider == "shazam"
        assert person.provider == "yolo"
        assert object_det.provider == "yolo"

    def test_create_with_config(self):
        """Test creating processors with config."""
        from mini_videorag.processors import ProcessorFactory

        config = {
            "ocr": {"provider": "easyocr", "languages": ["en", "fr"]},
            "person_detection": {"provider": "yolo", "model_path": "custom.pt"},
        }
        factory = ProcessorFactory(config)

        ocr = factory.create("ocr")
        assert ocr.languages == ["en", "fr"]

    def test_override_config_at_creation(self):
        """Test overriding config at creation time."""
        from mini_videorag.processors import ProcessorFactory

        config = {"ocr": {"provider": "easyocr", "languages": ["en"]}}
        factory = ProcessorFactory(config)

        ocr = factory.create("ocr", languages=["fr", "de"])
        assert ocr.languages == ["fr", "de"]

    def test_get_available_providers(self):
        """Test getting available providers."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        for processor_type in [
            "transcription",
            "ocr",
            "person_detection",
            "music_detection",
        ]:
            providers = factory.get_available_providers(processor_type)
            assert isinstance(providers, list)
            assert len(providers) > 0

    def test_get_default_provider(self):
        """Test getting default provider."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        for processor_type in [
            "transcription",
            "ocr",
            "person_detection",
            "music_detection",
        ]:
            default = factory.get_default_provider(processor_type)
            assert default is not None
            assert isinstance(default, str)

    def test_invalid_processor_type(self):
        """Test invalid processor type raises error."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        with pytest.raises(ValueError, match="Unknown processor type"):
            factory.create("invalid_processor")

    def test_invalid_provider(self):
        """Test invalid provider raises error."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        with pytest.raises(ValueError, match="Unknown provider"):
            factory.create("ocr", provider="invalid_provider")

    def test_from_env(self, monkeypatch):
        """Test creating factory from environment."""
        from mini_videorag.processors import ProcessorFactory

        monkeypatch.setenv("PROCESSOR_OCR_PROVIDER", "easyocr")
        monkeypatch.setenv("PROCESSOR_OCR_LANGUAGES", "en,fr")

        factory = ProcessorFactory.from_env()
        ocr = factory.create("ocr")

        assert ocr.provider == "easyocr"

    @pytest.mark.parametrize(
        "processor_type,expected_provider,expected_name,requires_audio,requires_video",
        [
            ("ocr", "easyocr", "ocr", False, True),  # OCR requires video frames
            ("music_detection", "shazam", "music_detection", True, False),
            (
                "person_detection",
                "yolo",
                "person_detection",
                False,
                True,
            ),  # YOLO requires video frames
            (
                "object_detection",
                "yolo",
                "object_detection",
                False,
                True,
            ),  # YOLO requires video frames
            ("frame_extraction", "opencv", "frame_extraction", False, True),
            # ("brand_detection", "huggingface", "brand_detection", False, True),  # HF - excluded due to import issues
            # ("content_safety", "huggingface", "content_safety", False, True),  # HF - excluded due to import issues
            ("subtitle_check", "ngram", "subtitle_check", True, False),  # Provider is "ngram"
        ],
    )
    def test_processor_initialization_properties(
        self, processor_type, expected_provider, expected_name, requires_audio, requires_video
    ):
        """Test that all processors initialize with correct default properties."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        processor = factory.create(processor_type)

        assert processor.provider == expected_provider
        assert processor.name == expected_name
        assert processor.requires_audio == requires_audio
        assert processor.requires_video == requires_video


@pytest.mark.unit
class TestProcessorFactoryRegistration:
    """Test runtime processor registration."""

    def test_register_custom_processor(self):
        """Test registering a custom processor at runtime."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        # Register using existing processor (just for testing registration mechanics)
        factory.register_processor(
            "test_custom",
            "test_provider",
            "mini_videorag.processors.ocr:EasyOCRProcessor",
            set_as_default=True,
        )

        # Verify it's registered
        assert "test_custom" in factory.get_available_processor_types()
        assert "test_provider" in factory.get_available_providers("test_custom")

        # Verify default is set
        assert factory.get_default_provider("test_custom") == "test_provider"

    def test_register_with_set_as_default(self):
        """Test setting custom processor as default."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        # Register with set_as_default
        factory.register_processor(
            "test_type", "test_provider", "test.module:TestClass", set_as_default=True
        )

        # Verify default is set
        assert factory.get_default_provider("test_type") == "test_provider"

    def test_register_invalid_class_path(self):
        """Test that invalid class_path raises ValueError."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        with pytest.raises(ValueError, match="Invalid class_path format"):
            factory.register_processor("test_type", "test_provider", "invalid_path_no_colon")

    def test_instance_level_registration(self):
        """Test that registration is instance-level, not global."""
        from mini_videorag.processors import ProcessorFactory

        factory1 = ProcessorFactory()
        factory2 = ProcessorFactory()

        # Register in factory1 only
        factory1.register_processor("test_type", "test_provider", "test.module:TestClass")

        # Verify factory1 has it
        assert "test_type" in factory1.get_available_processor_types()

        # Verify factory2 doesn't have it
        assert "test_type" not in factory2.get_available_processor_types()

    def test_register_new_provider_for_existing_type(self):
        """Test adding a new provider to an existing processor type."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()

        # Add new OCR provider
        factory.register_processor("ocr", "tesseract", "tesseract_pkg:TesseractOCR")

        # Verify both providers exist
        providers = factory.get_available_providers("ocr")
        assert "easyocr" in providers  # Built-in
        assert "tesseract" in providers  # Custom

    def test_discover_plugins_with_no_entry_points(self):
        """Test discover_plugins when no entry points exist."""
        from mini_videorag.processors import ProcessorFactory

        factory = ProcessorFactory()
        count = factory.discover_plugins()

        # Should return 0 (no third-party plugins installed)
        assert count == 0

    def test_auto_discover_parameter(self):
        """Test auto_discover parameter in __init__."""
        from mini_videorag.processors import ProcessorFactory

        # Should not raise error even if no plugins found
        factory = ProcessorFactory(auto_discover=True)

        # Should have all built-in processors
        assert "ocr" in factory.get_available_processor_types()
        assert "transcription" in factory.get_available_processor_types()
