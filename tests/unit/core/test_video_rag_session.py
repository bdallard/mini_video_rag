"""
Unit tests for VideoRAGSession (business logic without context manager).

These tests verify VideoRAGSession can be used without the context manager,
making it easier to test and suitable for long-running services.
"""

import pytest
from unittest.mock import Mock, MagicMock, patch
from pathlib import Path

from mini_videorag.core.video_rag_session import VideoRAGSession
from mini_videorag.core.pipeline import ProcessorPipeline, PipelineResult
from mini_videorag.core.processor import ProcessorResult
from mini_videorag.types import VideoRAGAnswer, VideoRAGSessionConfig

# Fixtures imported from conftest.py:
# - mock_pipeline: Standard mock ProcessorPipeline
# - test_video_path: Dummy test video file
# - resource_paths: Temporary resource paths


@pytest.mark.unit
class TestVideoRAGSessionBasics:
    """Test basic VideoRAGSession functionality."""

    def test_session_creation(self, mock_pipeline):
        """Test creating a VideoRAGSession instance."""
        config = VideoRAGSessionConfig(vlm_model="openai/gpt-4o-mini")
        session = VideoRAGSession(
            pipeline=mock_pipeline,
            output_schema=VideoRAGAnswer,
            session_config=config,
        )

        assert session is not None, "VideoRAGSession should initialize successfully"
        assert session.ready is False, "Session should not be ready before initialization"
        assert (
            session.vlm_model == "openai/gpt-4o-mini"
        ), "VLM model should match constructor argument"
        assert (
            session.output_schema == VideoRAGAnswer
        ), "Output schema should match constructor argument"

    def test_session_default_chunking_config(self, mock_pipeline):
        """Test that default chunk_size and chunk_overlap are set."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        assert session.chunk_size == 1000, "Default chunk_size should be 1000"
        assert session.chunk_overlap == 200, "Default chunk_overlap should be 200"

    def test_session_custom_chunking_config(self, mock_pipeline):
        """Test that custom chunk_size and chunk_overlap are loaded from session_config."""
        session_config = VideoRAGSessionConfig(chunk_size=2000, chunk_overlap=400)
        session = VideoRAGSession(pipeline=mock_pipeline, session_config=session_config)

        assert session.chunk_size == 2000, "chunk_size should match config value"
        assert session.chunk_overlap == 400, "chunk_overlap should match config value"

    def test_session_partial_chunking_config(self, mock_pipeline):
        """Test that partial chunking config uses defaults for missing values."""
        session_config = VideoRAGSessionConfig(chunk_size=1500)
        session = VideoRAGSession(pipeline=mock_pipeline, session_config=session_config)

        assert session.chunk_size == 1500, "chunk_size should match config value"
        assert session.chunk_overlap == 200, "chunk_overlap should use default value"

    def test_session_repr(self, mock_pipeline):
        """Test session string representations."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        repr_str = repr(session)
        assert "VideoRAGSession" in repr_str
        assert "ready=False" in repr_str

        str_str = str(session)
        assert "VideoRAGSession" in str_str
        assert "not initialized" in str_str

    def test_session_not_ready_before_init(self, mock_pipeline):
        """Test that session is not ready before initialization."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        assert session.ready is False, "Session should not be ready before initialization"
        assert session.metadata is None, "Metadata should be None before initialization"
        assert session.retriever_engine is None


@pytest.mark.unit
class TestVideoRAGSessionStateManagement:
    """Test session state management."""

    def test_cannot_ask_before_initialize(self, mock_pipeline):
        """Test that asking questions before initialize raises error."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        with pytest.raises(RuntimeError, match="not initialized"):
            session.ask("test question")

    def test_cannot_search_before_initialize(self, mock_pipeline):
        """Test that searching before initialize raises error."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        with pytest.raises(RuntimeError, match="not initialized"):
            session.search_lancedb("test query")

    def test_cleanup_resets_state(self, mock_pipeline):
        """Test that cleanup resets session state."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        # Set some state manually
        session.ready = True
        session.metadata = Mock()
        session.retriever_engine = Mock()
        session.question_counter = 5

        # Cleanup should reset everything
        session.cleanup()

        assert session.ready is False
        assert session.metadata is None
        assert session.retriever_engine is None
        assert session.question_counter == 0


@pytest.mark.unit
class TestVideoRAGSessionInitialization:
    """Test session initialization."""

    @patch("mini_videorag.core.video_rag_session.SimpleDirectoryReader")
    @patch("mini_videorag.core.video_rag_session.MultiModalVectorStoreIndex")
    def test_initialize_with_local_video(
        self, mock_index, mock_reader, mock_pipeline, test_video_path, resource_paths
    ):
        """Test initializing session with local video file."""
        # Mock image reader
        mock_reader.return_value.load_data.return_value = []

        # Mock index
        mock_retriever = Mock()
        mock_index.from_documents.return_value.as_retriever.return_value = mock_retriever

        session_config = VideoRAGSessionConfig(enable_subtitle_check=False)
        session = VideoRAGSession(
            pipeline=mock_pipeline,
            session_config=session_config,
        )

        # Initialize
        result = session.initialize(video_path=test_video_path, num_frames=5, **resource_paths)

        # Verify
        assert session.ready is True
        assert session.metadata is not None
        assert result == mock_pipeline.run_all.return_value
        assert session.retriever_engine is not None

        # Verify pipeline was called
        mock_pipeline.run_all.assert_called_once()

    @patch("mini_videorag.core.video_rag_session.download_video_from_url")
    @patch("mini_videorag.core.video_rag_session.SimpleDirectoryReader")
    @patch("mini_videorag.core.video_rag_session.MultiModalVectorStoreIndex")
    def test_initialize_with_url(
        self,
        mock_index,
        mock_reader,
        mock_download,
        mock_pipeline,
        resource_paths,
        tmp_path,
    ):
        """Test initializing session with video URL."""
        # Mock dependencies
        mock_reader.return_value.load_data.return_value = []
        mock_retriever = Mock()
        mock_index.from_documents.return_value.as_retriever.return_value = mock_retriever

        session_config = VideoRAGSessionConfig(enable_subtitle_check=False)
        session = VideoRAGSession(pipeline=mock_pipeline, session_config=session_config)

        video_dest = tmp_path / "downloaded.mp4"

        # Initialize with URL
        result = session.initialize(
            video_path="https://example.com/video.mp4",
            video_dest_path=str(video_dest),
            num_frames=5,
            **resource_paths,
        )

        # Verify download was called
        mock_download.assert_called_once_with("https://example.com/video.mp4", str(video_dest))

        assert session.ready is True

    @patch("llama_index.core.node_parser.SentenceSplitter")
    @patch("mini_videorag.core.video_rag_session.MultiModalVectorStoreIndex")
    @patch("mini_videorag.core.video_rag_session.SimpleDirectoryReader")
    def test_initialize_uses_custom_chunking_config(
        self, mock_reader, mock_index, mock_splitter, mock_pipeline, test_video_path, resource_paths
    ):
        """Test that custom chunk_size and chunk_overlap are used during initialization."""
        # Mock dependencies
        mock_reader.return_value.load_data.return_value = []
        mock_retriever = Mock()
        mock_index.from_documents.return_value.as_retriever.return_value = mock_retriever

        # Mock SentenceSplitter instance
        mock_splitter_instance = Mock()
        mock_splitter.return_value = mock_splitter_instance

        # Create session with custom chunking config
        config = {"video_rag": {"chunk_size": 1500, "chunk_overlap": 300}}
        session_config = VideoRAGSessionConfig(
            enable_subtitle_check=False, chunk_size=1500, chunk_overlap=300
        )
        session = VideoRAGSession(
            pipeline=mock_pipeline,
            session_config=session_config,
            config=config,
        )

        # Initialize
        session.initialize(video_path=test_video_path, num_frames=5, **resource_paths)

        # Verify SentenceSplitter was called with custom config
        mock_splitter.assert_called_once_with(chunk_size=1500, chunk_overlap=300)

        # Verify the splitter was passed to index creation
        mock_index.from_documents.assert_called_once()
        call_kwargs = mock_index.from_documents.call_args[1]
        assert "transformations" in call_kwargs
        assert mock_splitter_instance in call_kwargs["transformations"]


@pytest.mark.unit
class TestVideoRAGSessionContextBuilding:
    """Test context building logic."""

    def test_build_context_with_metadata(self, mock_pipeline):
        """Test building context from metadata."""
        session = VideoRAGSession(pipeline=mock_pipeline)

        # Set up metadata
        mock_result = PipelineResult(video_id="test")
        mock_result.results = {
            "transcription": ProcessorResult(
                processor_name="transcription",
                video_id="test",
                success=True,
                data={"text": "Test transcription"},
            )
        }
        session.metadata = mock_result

        with patch("mini_videorag.core.metadata_builder.MetadataBuilder") as mock_builder:
            mock_builder.return_value.build_context_summary.return_value = "Test context"

            context = session._build_context()

            assert context == "Test context"
            mock_builder.assert_called_once_with(mock_result)

    def test_build_context_without_metadata(self, mock_pipeline):
        """Test building context when no metadata available."""
        session = VideoRAGSession(pipeline=mock_pipeline)
        session.metadata = None

        context = session._build_context()

        assert context == ""


@pytest.mark.unit
class TestVideoRAGSessionReuse:
    """Test that session can be reused for multiple videos."""

    @patch("mini_videorag.core.video_rag_session.SimpleDirectoryReader")
    @patch("mini_videorag.core.video_rag_session.MultiModalVectorStoreIndex")
    def test_session_reuse(self, mock_index, mock_reader, mock_pipeline, test_video_path, tmp_path):
        """Test reusing session for multiple videos."""
        # Mock dependencies
        mock_reader.return_value.load_data.return_value = []
        mock_retriever = Mock()
        mock_index.from_documents.return_value.as_retriever.return_value = mock_retriever

        # Configure pipeline to return different PipelineResult instances
        call_count = [0]  # Use list to allow mutation in nested function

        def create_pipeline_result(*args, **kwargs):
            call_count[0] += 1
            result = PipelineResult(video_id=f"test_video_{call_count[0]}")
            result.results = {
                "transcription": ProcessorResult(
                    processor_name="transcription",
                    video_id=f"test_video_{call_count[0]}",
                    success=True,
                    data={"text": f"Test transcription {call_count[0]}"},
                ),
                "ocr": ProcessorResult(
                    processor_name="ocr",
                    video_id=f"test_video_{call_count[0]}",
                    success=True,
                    data={"texts": [f"Test OCR {call_count[0]}"]},
                ),
            }
            return result

        mock_pipeline.run_all.side_effect = create_pipeline_result

        session_config = VideoRAGSessionConfig(enable_subtitle_check=False)
        session = VideoRAGSession(pipeline=mock_pipeline, session_config=session_config)

        # Process first video
        frames_dir_1 = tmp_path / "video1" / "frames"
        frames_dir_1.mkdir(parents=True)

        session.initialize(
            video_path=test_video_path,
            frames_dir=str(frames_dir_1),
            lance_db_text_path=str(tmp_path / "video1" / "lance_text"),
            lance_db_image_path=str(tmp_path / "video1" / "lance_image"),
            num_frames=5,
        )

        assert session.ready is True
        first_metadata = session.metadata

        # Cleanup after first video
        session.cleanup()
        assert session.ready is False
        assert session.metadata is None

        # Process second video
        frames_dir_2 = tmp_path / "video2" / "frames"
        frames_dir_2.mkdir(parents=True)

        session.initialize(
            video_path=test_video_path,
            frames_dir=str(frames_dir_2),
            lance_db_text_path=str(tmp_path / "video2" / "lance_text"),
            lance_db_image_path=str(tmp_path / "video2" / "lance_image"),
            num_frames=5,
        )

        assert session.ready is True
        assert session.metadata is not None
        assert session.metadata != first_metadata  # Different metadata

        session.cleanup()


@pytest.mark.unit
class TestVideoRAGSessionVLM:
    """Test VLM interaction."""

    @patch("mini_videorag.core.video_rag_session.completion")
    def test_vlm_answer_successful_parse(self, mock_completion, mock_pipeline):
        """Test successful VLM response parsing."""
        # Mock VLM response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = '{"answer": "yes", "confidence_score": 0.95}'
        mock_completion.return_value = mock_response

        session = VideoRAGSession(pipeline=mock_pipeline, output_schema=VideoRAGAnswer)
        session.metadata = PipelineResult(video_id="test")

        answer = session._vlm_answer("test question", "test context", [])

        assert isinstance(answer, VideoRAGAnswer)
        assert answer.answer == "yes"
        assert answer.confidence_score == 0.95

    @patch("mini_videorag.core.video_rag_session.completion")
    def test_vlm_answer_parse_error_fallback(self, mock_completion, mock_pipeline):
        """Test VLM response parsing error handling."""
        # Mock invalid JSON response
        mock_response = Mock()
        mock_response.choices = [Mock()]
        mock_response.choices[0].message.content = "invalid json"
        mock_completion.return_value = mock_response

        session = VideoRAGSession(pipeline=mock_pipeline, output_schema=VideoRAGAnswer)
        session.metadata = PipelineResult(video_id="test")

        answer = session._vlm_answer("test question", "test context", [])

        # Should return default answer on parse error
        assert isinstance(answer, VideoRAGAnswer)
        assert answer.answer == "cannot_answer"
        assert answer.confidence_score == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
