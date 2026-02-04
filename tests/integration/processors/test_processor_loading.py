"""Integration tests for processor loading with real dependencies."""

import pytest
from mini_videorag.processors import ProcessorFactory


class TestProcessorLoading:
    """Test processors load correctly with dependencies."""

    @pytest.mark.integration
    def test_frame_extraction_processor_loads(self):
        """Test frame extraction processor loads without ML dependencies."""
        factory = ProcessorFactory()
        processor = factory.create("frame_extraction")

        assert processor is not None
        assert processor.name == "frame_extraction"
        assert processor.provider == "opencv"

    @pytest.mark.integration
    def test_factory_can_create_lightweight_processors(self):
        """Test factory can create processors without heavy dependencies."""
        factory = ProcessorFactory()
        lightweight_procs = ["frame_extraction", "subtitle_check"]

        for proc_type in lightweight_procs:
            processor = factory.create(proc_type)
            assert processor is not None
            assert processor.name == proc_type
