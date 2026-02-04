# Testing Guide

Here is the testing guide for the project. Follow these guidelines if you want to add a feature, fix a bug or create a PR please.

## Structure

```
tests/
├── unit/              # Fast, isolated tests (mocked dependencies)
│   ├── core/         # mini_videorag/core/
│   ├── processors/   # mini_videorag/processors/
│   ├── utils/        # mini_videorag/utils/
│   └── ...          # Mirrors source structure
├── integration/      # Real dependencies (processors, DB)
└── e2e/             # End-to-end workflows
```

**Rule**: Tests mirror source code structure
- Source: `mini_videorag/core/llm.py` → Test: `tests/unit/core/test_llm.py`

## Quick Start

```bash
# Fast CI (1-5 sec) - RECOMMENDED
make test-ci
pytest tests/unit/ -m "not slow and not requires_download"

# Pre-push (1-3 min)
pytest tests/unit/ tests/integration/ -m "not slow and not requires_download"

# Full suite (10-30 min)
make test
pytest
```

## Running Tests

### By Type
```bash
pytest tests/unit/              
pytest tests/integration/       
pytest tests/e2e/               
```

### By Module
```bash
pytest tests/unit/core/         
pytest tests/unit/processors/ocr/ 
pytest tests/unit/core/test_llm.py 
```

### By Marker
```bash
pytest -m "not slow"                        
pytest -m "not requires_download"           
pytest -m "not slow and not requires_download"  
```

### With Coverage
```bash
pytest --cov=mini_videorag --cov-report=html
make test-coverage
```

## Markers

Don't forget to add the marker to the test function for heavy tests and not put these inside the git CI 🙏

- `@pytest.mark.slow` - Test takes >10 seconds
- `@pytest.mark.requires_download` - Downloads models/files
- `@pytest.mark.integration` - Uses real dependencies

## Makefile Commands

```bash
make test           # Full suite (includes downloads)
make test-ci        # Fast CI mode (skip slow/downloads)
make test-all       # All Python versions (3.10, 3.11, 3.12)
make test-coverage  # With coverage report
make test-e2e       # E2E tests only
make lint           # Pylint + mypy + format check
make format         # Auto-format with black
```

## Tox

```bash
tox -e py310        
tox -e py311        
tox -e py312        
tox -e coverage     
tox -e lint         
tox                 
```

## Writing Tests

### Determine Test Type
- **Mocked dependencies?** → `tests/unit/`
- **Real processors/DB?** → `tests/integration/`
- **Full workflow?** → `tests/e2e/`

### Mirror Source Structure

Please follow the source code structure for the tests. 

### Use Fixtures
```python
# Unit tests
def test_something(mock_pipeline):
    pass

# Integration tests  
def test_something(real_test_video_path):
    pass
```

### Naming Convention

```python
# File: test_<module>.py
# Class: Test<Feature>
# Method: test_<what>_<condition>_<expected>

class TestLLMMessage:
    def test_validate_messages_empty_list_raises(self):
        pass
```

## Fixtures

### Global (`tests/conftest.py`)
- `test_video_path` - Fake video file
- `resource_paths` - Temporary directories
- `openai_api_key` - API key (skip if missing)
- `di_config` - DI configuration

### Unit (`tests/unit/conftest.py`)
- `mock_pipeline` - Mock ProcessorPipeline
- `mock_pipeline_factory` - Factory for custom mocks

### Integration (`tests/integration/conftest.py`)
- `real_test_video_path` - Real test video
- `video_rag_session` - VideoRAG session
- `initialized_session` - Ready session

## CI/CD

```bash
# Fast CI (every commit) - 1-5 sec
pytest tests/unit/ -m "not slow and not requires_download"

# Pre-push - 1-3 min
pytest tests/unit/ tests/integration/ -m "not slow and not requires_download"

```

## Configuration

- **tox.ini** - Tox environments
- **pyproject.toml** - Pytest config, build config, dependencies
- **.pylintrc** - Pylint rules
- **config/video_rag_config.yml** - Processor and workflow config

## Testing Custom Processors

Mini VideoRAG supports three extensibility methods. All require proper testing.

### 1. Runtime Registration API

Test programmatic processor registration:

```python
@pytest.mark.unit
def test_custom_processor_runtime_registration():
    """Test registering custom processor at runtime."""
    from mini_videorag.processors import ProcessorFactory

    factory = ProcessorFactory()

    # Register custom processor
    factory.register_processor(
        processor_type="scene_detection",
        provider="opencv",
        class_path="my_package.processors:OpenCVSceneDetector",
        set_as_default=True
    )

    # Verify registration
    assert "scene_detection" in factory.get_available_processor_types()
    assert "opencv" in factory.get_available_providers("scene_detection")
    assert factory.get_default_provider("scene_detection") == "opencv"
```

### 2. Entry Points (Plugin System)

Test plugin discovery (for package authors):

```python
@pytest.mark.unit
def test_discover_plugins():
    """Test entry point discovery."""
    from mini_videorag.processors import ProcessorFactory

    factory = ProcessorFactory()
    count = factory.discover_plugins()

    # Should not raise error even if no plugins found
    assert count >= 0

    # Test auto-discover parameter
    factory_auto = ProcessorFactory(auto_discover=True)
    assert "ocr" in factory_auto.get_available_processor_types()
```

### 3. YAML Configuration

Test YAML-based registration (most common):

```python
@pytest.mark.unit
def test_yaml_custom_processors():
    """Test YAML-based custom processor registration."""
    from mini_videorag.utils.config_loader import create_processor_factory_from_config

    config = {
        "processors": {},
        "custom_processors": [
            {
                "processor_type": "scene_detection",
                "provider": "opencv",
                "class_path": "my_package.processors:OpenCVSceneDetector",
                "default": True,
            }
        ],
    }

    factory = create_processor_factory_from_config(config)

    # Verify registration
    assert "scene_detection" in factory.get_available_processor_types()
    assert factory.get_default_provider("scene_detection") == "opencv"
```

### Testing Custom Processor Implementation

Test your custom processor's business logic:

```python
@pytest.mark.unit
class TestCustomSceneDetector:
    """Test custom scene detection processor."""

    def test_initialization(self):
        """Test processor initializes correctly."""
        # Lazy import to avoid loading dependencies
        from my_package.processors import OpenCVSceneDetector

        processor = OpenCVSceneDetector()
        assert processor.name == "scene_detection"
        assert processor.provider == "opencv"

    def test_process_valid_video(self):
        """Test processing valid video."""
        from my_package.processors import OpenCVSceneDetector

        processor = OpenCVSceneDetector()
        result = processor.process("test_video.mp4", "video_123")

        assert result.success is True
        assert result.video_id == "video_123"
        assert "scene_changes" in result.data

    @pytest.mark.slow
    def test_process_large_video(self):
        """Test processing large video file."""
        # Mark as slow for CI exclusion
        pass
```

### Testing YAML Integration with Pipeline

Test custom processors work in full pipeline:

```python
@pytest.mark.integration
def test_custom_processor_in_pipeline():
    """Test custom processor works in pipeline workflow."""
    from mini_videorag.utils.config_loader import create_pipeline_from_config

    config = {
        "processors": {},
        "custom_processors": [
            {
                "processor_type": "scene_detection",
                "provider": "opencv",
                "class_path": "my_package.processors:OpenCVSceneDetector",
                "default": True,
            }
        ],
        "workflow": {
            "scene_detection": {
                "depends_on": ["frame_extraction"],
                "enabled": True
            }
        }
    }

    pipeline = create_pipeline_from_config(config)

    # Verify processor in factory
    assert "scene_detection" in pipeline.processor_factory.get_available_processor_types()

    # Verify workflow configured
    assert "scene_detection" in pipeline.workflow
```

### Testing Invalid Configurations

Test error handling for invalid YAML configs:

```python
@pytest.mark.unit
def test_invalid_yaml_config_skipped():
    """Test that invalid custom processor configs are skipped gracefully."""
    from mini_videorag.utils.config_loader import create_processor_factory_from_config

    config = {
        "processors": {},
        "custom_processors": [
            {
                "processor_type": "valid_type",
                "provider": "valid_provider",
                "class_path": "my_package:ValidProcessor",
            },
            {
                # Missing required fields - should be skipped
                "processor_type": "invalid_type",
            },
        ],
    }

    factory = create_processor_factory_from_config(config)

    # Valid processor registered
    assert "valid_type" in factory.get_available_processor_types()

    # Invalid processor skipped (no error raised)
    assert "invalid_type" not in factory.get_available_processor_types()
```

### Best Practices for Custom Processors

✅ **Lazy imports** - Import processor inside test functions
✅ **Test registration** - Verify processor appears in factory
✅ **Test creation** - Verify factory can create instances
✅ **Test business logic** - Test process() method behavior
✅ **Test integration** - Test with pipeline workflow
✅ **Test error cases** - Invalid configs, missing files, etc.
✅ **Mark slow tests** - Use `@pytest.mark.slow` for heavy operations

❌ Don't load ML models in unit tests
❌ Don't test processor without factory registration
❌ Don't skip validation/error case testing

### Example Test File Structure

For a custom processor package:

```
my-processors/
├── my_processors/
│   ├── __init__.py
│   └── scene_detector.py
└── tests/
    ├── conftest.py
    ├── unit/
    │   └── test_scene_detector.py       # Business logic
    └── integration/
        └── test_scene_detector_pipeline.py  # Pipeline integration
```

### References

- **Centralized Tests**: `tests/unit/processors/test_factory.py` - Parametrized processor initialization tests
- **YAML Tests**: `tests/unit/utils/test_config_loader.py` - YAML registration tests (TestCustomProcessorsYAML class)
- **Factory Tests**: `tests/unit/processors/test_factory.py` - Runtime registration tests (TestProcessorFactoryRegistration class)

## Best Practices

✅ Mirror source structure
✅ Use appropriate test type
✅ Mock external dependencies in unit tests
✅ Mark slow tests with `@pytest.mark.slow`
✅ Mark download tests with `@pytest.mark.requires_download`

❌ Don't mix unit/integration tests
❌ Don't load ML models in unit tests
❌ Don't put all tests in root
