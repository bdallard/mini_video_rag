"""Tests for ProcessorPipeline workflow functionality."""

import pytest
from mini_videorag.core.pipeline import ProcessorPipeline, PipelineResult
from mini_videorag.core.processor import ProcessorResult
from mini_videorag.processors import ProcessorFactory
from mini_videorag.types import WorkflowStepConfig


@pytest.mark.unit
class TestProcessorPipeline:
    """Test ProcessorPipeline with and without workflow."""

    def test_pipeline_without_workflow(self):
        """Test pipeline works without workflow (backwards compatibility)."""
        factory = ProcessorFactory({})
        pipeline = ProcessorPipeline(processor_factory=factory)

        assert pipeline.workflow == {}
        assert len(pipeline.available_processors) > 0

    def test_pipeline_with_workflow(self):
        """Test pipeline with workflow configuration."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
            "ocr": WorkflowStepConfig(depends_on=["transcription"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        assert pipeline.workflow == workflow
        assert "transcription" in pipeline.workflow
        assert "ocr" in pipeline.workflow

    def test_resolve_execution_order_no_deps(self):
        """Test execution order with no dependencies (parallel processors)."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
            "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
            "music_detection": WorkflowStepConfig(depends_on=[], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        processors = ["transcription", "ocr", "music_detection"]
        ordered = pipeline._resolve_execution_order(processors)

        # Order doesn't matter when no dependencies
        assert set(ordered) == set(processors)

    def test_resolve_execution_order_with_deps(self):
        """Test execution order with dependencies (sequential processors)."""
        factory = ProcessorFactory({})
        workflow = {
            "frame_extraction": WorkflowStepConfig(depends_on=[], enabled=True),
            "content_safety": WorkflowStepConfig(depends_on=["frame_extraction"], enabled=True),
            "brand_detection": WorkflowStepConfig(depends_on=["frame_extraction"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        processors = ["content_safety", "brand_detection", "frame_extraction"]
        ordered = pipeline._resolve_execution_order(processors)

        # frame_extraction must run before content_safety and brand_detection
        assert ordered.index("frame_extraction") < ordered.index("content_safety")
        assert ordered.index("frame_extraction") < ordered.index("brand_detection")

    def test_resolve_execution_order_multi_deps(self):
        """Test execution order with multiple dependencies."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
            "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
            "subtitle_check": WorkflowStepConfig(depends_on=["transcription", "ocr"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        processors = ["subtitle_check", "transcription", "ocr"]
        ordered = pipeline._resolve_execution_order(processors)

        # transcription and ocr can be in any order, but both before subtitle_check
        assert ordered.index("transcription") < ordered.index("subtitle_check")
        assert ordered.index("ocr") < ordered.index("subtitle_check")

    def test_should_run_processor_no_workflow(self):
        """Test processor should run when no workflow defined."""
        factory = ProcessorFactory({})
        pipeline = ProcessorPipeline(processor_factory=factory)

        results = {}
        assert pipeline._should_run_processor("transcription", results) is True

    def test_should_run_processor_with_satisfied_deps(self):
        """Test processor should run when dependencies satisfied."""
        factory = ProcessorFactory({})
        workflow = {
            "frame_extraction": WorkflowStepConfig(depends_on=[], enabled=True),
            "content_safety": WorkflowStepConfig(depends_on=["frame_extraction"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        results = {
            "frame_extraction": ProcessorResult(
                processor_name="frame_extraction", video_id="test", success=True
            )
        }

        assert pipeline._should_run_processor("content_safety", results) is True

    def test_should_run_processor_with_failed_deps(self):
        """Test processor should not run when dependencies failed."""
        factory = ProcessorFactory({})
        workflow = {
            "frame_extraction": WorkflowStepConfig(depends_on=[], enabled=True),
            "brand_detection": WorkflowStepConfig(depends_on=["frame_extraction"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        results = {
            "frame_extraction": ProcessorResult(
                processor_name="frame_extraction",
                video_id="test",
                success=False,
                error="Failed",
            )
        }

        assert pipeline._should_run_processor("brand_detection", results) is False

    def test_should_run_processor_with_multi_deps_satisfied(self):
        """Test processor should run when all dependencies are satisfied."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
            "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
            "subtitle_check": WorkflowStepConfig(depends_on=["transcription", "ocr"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        results = {
            "transcription": ProcessorResult(
                processor_name="transcription", video_id="test", success=True
            ),
            "ocr": ProcessorResult(processor_name="ocr", video_id="test", success=True),
        }

        assert pipeline._should_run_processor("subtitle_check", results) is True

    def test_should_run_processor_with_multi_deps_one_failed(self):
        """Test processor should not run when any dependency failed."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
            "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
            "subtitle_check": WorkflowStepConfig(depends_on=["transcription", "ocr"], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        results = {
            "transcription": ProcessorResult(
                processor_name="transcription", video_id="test", success=True
            ),
            "ocr": ProcessorResult(
                processor_name="ocr", video_id="test", success=False, error="OCR failed"
            ),
        }

        assert pipeline._should_run_processor("subtitle_check", results) is False

    def test_should_run_processor_with_condition_true(self):
        """Test processor should run when condition returns True."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(
                depends_on=[], enabled=True, condition=lambda r: True
            )
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        results = {}
        assert pipeline._should_run_processor("transcription", results) is True

    def test_should_run_processor_with_condition_false(self):
        """Test processor should not run when condition returns False."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(
                depends_on=[], enabled=True, condition=lambda r: False
            )
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        results = {}
        assert pipeline._should_run_processor("transcription", results) is False

    def test_run_all_with_workflow(self):
        """Test run_all uses workflow processors when defined."""
        factory = ProcessorFactory({})
        workflow = {
            "transcription": WorkflowStepConfig(depends_on=[], enabled=True),
            "ocr": WorkflowStepConfig(depends_on=[], enabled=True),
        }
        pipeline = ProcessorPipeline(processor_factory=factory, workflow=workflow)

        # Should only run processors in workflow
        assert set(workflow.keys()) <= set(pipeline.available_processors)


class TestWorkflowIntegration:
    """Integration tests for workflow with config loader."""

    def test_load_workflow_from_config(self):
        """Test loading workflow from config."""
        from mini_videorag.utils.config_loader import (
            load_video_rag_config,
            create_pipeline_from_config,
        )

        config = load_video_rag_config()
        pipeline = create_pipeline_from_config(config)

        # Should have loaded workflow
        assert pipeline.workflow is not None
        assert len(pipeline.workflow) > 0

        # Check workflow structure (WorkflowStepConfig instances)
        for proc_name, proc_config in pipeline.workflow.items():
            assert isinstance(proc_config, WorkflowStepConfig)
            assert isinstance(proc_config.depends_on, list)
            assert isinstance(proc_config.enabled, bool)

    def test_config_workflow_dag_structure(self):
        """Test that config workflow matches expected DAG structure."""
        from mini_videorag.utils.config_loader import (
            load_video_rag_config,
            create_pipeline_from_config,
        )

        config = load_video_rag_config()
        pipeline = create_pipeline_from_config(config)

        # Stage 1: Parallel processors (no dependencies)
        stage1_processors = ["frame_extraction", "transcription", "music_detection"]

        for proc in stage1_processors:
            if proc in pipeline.workflow:
                assert pipeline.workflow[proc].depends_on == []

        # Stage 2: Processors depending on frame_extraction
        if "brand_detection" in pipeline.workflow:
            assert "frame_extraction" in pipeline.workflow["brand_detection"].depends_on

        if "content_safety" in pipeline.workflow:
            assert "frame_extraction" in pipeline.workflow["content_safety"].depends_on

        # Stage 3: Processors depending on multiple Stage 1 processors
        if "subtitle_check" in pipeline.workflow:
            deps = pipeline.workflow["subtitle_check"].depends_on
            assert "ocr" in deps
            assert "transcription" in deps

    def test_config_workflow_execution_order(self):
        """Test that config workflow respects execution order."""
        from mini_videorag.utils.config_loader import (
            load_video_rag_config,
            create_pipeline_from_config,
        )

        config = load_video_rag_config()
        pipeline = create_pipeline_from_config(config)

        # Get all enabled processors
        enabled_processors = [name for name, cfg in pipeline.workflow.items() if cfg.enabled]

        # Resolve execution order
        ordered = pipeline._resolve_execution_order(enabled_processors)

        # Verify dependencies are respected
        for i, proc in enumerate(ordered):
            deps = pipeline.workflow[proc].depends_on
            for dep in deps:
                if dep in ordered:
                    # Dependency must appear before processor
                    assert (
                        ordered.index(dep) < i
                    ), f"{dep} must run before {proc} in execution order"
