"""Simple tests for VideoRAG context manager focusing on core functionality."""

import pytest
from unittest.mock import Mock, patch
from mini_videorag.core.video_rag import VideoRAG
from mini_videorag.types import VideoRAGAnswer, VideoRAGSessionConfig
from pydantic import BaseModel, Field


class TestVideoRAGBasics:
    """Test VideoRAG basic initialization and properties."""

    def test_initialization_defaults(self, mock_pipeline):
        """Test VideoRAG initialization with defaults."""
        rag = VideoRAG(pipeline=mock_pipeline)
        assert rag.debug is False
        assert rag._session is not None
        assert rag._session.pipeline == mock_pipeline

    def test_initialization_debug_mode(self, mock_pipeline):
        """Test VideoRAG with debug enabled."""
        rag = VideoRAG(pipeline=mock_pipeline, debug=True)
        assert rag.debug is True

    def test_repr_contains_relevant_info(self, mock_pipeline):
        """Test __repr__ contains VideoRAG and debug info."""
        rag = VideoRAG(pipeline=mock_pipeline, debug=True)
        repr_str = repr(rag)
        assert "VideoRAG" in repr_str
        assert "debug=True" in repr_str

    def test_str_delegates_to_session(self, mock_pipeline):
        """Test __str__ delegates to session."""
        rag = VideoRAG(pipeline=mock_pipeline)
        str_result = str(rag)
        # Should contain session info
        assert "VideoRAGSession" in str_result

    def test_initialization_with_config(self, mock_pipeline):
        """Test VideoRAG initialization with config dict."""
        config = {"video_rag": {"debug": False}}
        rag = VideoRAG(pipeline=mock_pipeline, config=config)
        assert rag._session.config == config


class TestVideoRAGContextManager:
    """Test VideoRAG context manager behavior."""

    def test_enter_creates_temp_resources(self, mock_pipeline):
        """Test __enter__ creates temporary resources."""
        rag = VideoRAG(pipeline=mock_pipeline)

        assert rag.root_dir is None
        with rag:
            assert rag.root_dir is not None
            assert rag.video_path is not None
            assert rag.frames_dir is not None
            assert rag.lance_db_text is not None
            assert rag.lance_db_image is not None

    def test_exit_cleans_up_in_normal_mode(self, mock_pipeline):
        """Test __exit__ cleans up resources in normal mode."""
        rag = VideoRAG(pipeline=mock_pipeline, debug=False)

        with rag:
            temp_dir = rag.root_dir

        # After exit, resources should be None
        assert rag.root_dir is None
        assert rag.video_path is None

    def test_exit_preserves_in_debug_mode(self, mock_pipeline):
        """Test __exit__ preserves resources in debug mode."""
        rag = VideoRAG(pipeline=mock_pipeline, debug=True)

        with patch("os.makedirs"):
            with rag:
                debug_dir_name = rag.root_dir.name

            # In debug mode, root_dir should still be set
            assert rag.root_dir is not None
            assert "debug_videorag_" in debug_dir_name

    def test_init_raises_outside_context(self, mock_pipeline):
        """Test init() raises error when not in context manager."""
        rag = VideoRAG(pipeline=mock_pipeline)

        with pytest.raises(RuntimeError, match="Must be used as context manager"):
            rag.init("test_video.mp4")

    def test_exit_calls_session_cleanup(self, mock_pipeline):
        """Test __exit__ calls session.cleanup()."""
        rag = VideoRAG(pipeline=mock_pipeline)

        with patch.object(rag._session, "cleanup") as mock_cleanup:
            with rag:
                pass
            assert mock_cleanup.called


class TestVideoRAGProperties:
    """Test VideoRAG property delegation to session."""

    def test_ready_property(self, mock_pipeline):
        """Test ready property delegates to session."""
        rag = VideoRAG(pipeline=mock_pipeline)
        # Session not initialized, so should be False
        assert rag.ready is False

    def test_metadata_property(self, mock_pipeline):
        """Test metadata property delegates to session."""
        rag = VideoRAG(pipeline=mock_pipeline)
        assert rag.metadata is None

    def test_retriever_engine_property(self, mock_pipeline):
        """Test retriever_engine property delegates to session."""
        rag = VideoRAG(pipeline=mock_pipeline)
        assert rag.retriever_engine is None

    def test_output_dir_property(self, mock_pipeline):
        """Test output_dir property delegates to session."""
        rag = VideoRAG(pipeline=mock_pipeline)
        assert rag.output_dir is None

    def test_question_counter_property(self, mock_pipeline):
        """Test question_counter property delegates to session."""
        rag = VideoRAG(pipeline=mock_pipeline)
        assert rag.question_counter == 0

    def test_pipeline_property(self, mock_pipeline):
        """Test pipeline property returns correct pipeline."""
        rag = VideoRAG(pipeline=mock_pipeline)
        assert rag.pipeline == mock_pipeline


class TestVideoRAGFromConfig:
    """Test VideoRAG.from_config class method."""

    def test_from_config_with_dict(self, mock_pipeline):
        """Test from_config with config_dict."""
        config_dict = {
            "video_rag": {
                "debug": True,
                "vlm_model": "openai/gpt-4o",
            }
        }
        rag = VideoRAG.from_config(pipeline=mock_pipeline, config_dict=config_dict)
        assert rag.debug is True
        assert rag._session.vlm_model == "openai/gpt-4o"

    def test_from_config_defaults_for_missing_section(self, mock_pipeline):
        """Test from_config uses defaults when video_rag section missing."""
        config_dict = {"processors": {}}
        rag = VideoRAG.from_config(pipeline=mock_pipeline, config_dict=config_dict)
        # Should use defaults
        assert rag.debug is False

    def test_from_config_loads_file(self, mock_pipeline):
        """Test from_config can load from file path."""
        test_config = {"video_rag": {"debug": False}}

        with patch("mini_videorag.utils.config_loader.load_video_rag_config") as mock_load:
            mock_load.return_value = test_config
            rag = VideoRAG.from_config(pipeline=mock_pipeline, config_path="test_config.yml")
            assert mock_load.called
            assert rag._session.config == test_config
