"""
End-to-end tests for VideoRAG pipeline with realistic test scenarios.

Tests the complete VideoRAG flow with real processors (except transcription which is mocked to save costs).
Similar to scripts/quick_debug.py but with assertions and test coverage.

Configuration:
- Uses tests/test_config.yml for test-specific settings (faster, no outputs)
- Transcription processor is mocked with @patch to avoid OpenAI transcription costs
- Mock data is defined in MOCK_TRANSCRIPT_DATA constant below

Test video: tests/data/test_subtitle_person_foods.mp4
Requires: OPENAI_API_KEY environment variable (for VLM only, not transcription)

Run with: pytest tests/test_video_rag_e2e.py -v
"""

import os
import pytest
from pathlib import Path
from typing import Dict, List
from pydantic import BaseModel, Field
from unittest.mock import patch
from mini_videorag.utils.config_loader import (
    load_video_rag_config,
    create_pipeline_from_config,
)
from mini_videorag.core.video_rag import VideoRAG
from mini_videorag.types.video_rag import VideoRAGAnswer, DetailedAnswer
from mini_videorag.core.processor import ProcessorResult


# Mock transcript data for test_subtitle_person_foods.mp4
MOCK_TRANSCRIPT_DATA = {
    "original_transcript": "Et j'ai la flemme, c'est vraiment pour me nourrir. Facile, sel, poivre. Pas le temps, personne fait quelqu'un comme ça. Je fais chauffer de l'eau, on se calme, ça prend deux secondes à cuire. Tout ce qui est petit, on va prendre la petite poudre balance. On égoutte dans le bocal la sauce magique. Sauce soja foncée, sauce huître. Les pâtes de riz dedans, je mélange. Je pourrais le manger comme ça direct, c'est archi bon avec un peu de citron, c'est nickel. Mais je vais pas le manger maintenant. J'ai la flemme, mais j'ai envie d'un truc très très très frate. Dans une poêle, je mets de l'huile. On met l'oeuf de tout à l'heure, je vais cuire un coup d'oeuf. Et si vous avez pas de gueule, vous faites pas ça. Et on vient mettre des tranches de raclette. On met des pâtes de riz sur le fromage délicatement. On rabat les bords. C'est chilien. C'est trop beau. Comme on s'aime soi-même, on va faire une petite déco. Ça c'est de la poudre qu'on trouve chez le Jap là. La poudre que tu mets dans la salle de foie et tout. Ça me donne presque envie de dormir dessus. C'est fait en 15 minutes max. Ça là, frappe atomique.",
    "english_transcript": "And I am lazy, it's really just to feed myself. Easy, salt, pepper. No time, nobody does someone like that. I heat up water, let's calm down, it takes two seconds to cook. Anything small, we'll take the small powder scale. We drain the magic sauce into the jar. Dark soy sauce, oyster sauce. Rice noodles in it, I mix. I could eat it like that right away, it's super good with a little lemon, it's perfect. But I won't eat it now. I'm lazy, but I want something very, very, very frate. In a skillet, I put oil. We add the egg from earlier, I'll cook an egg. And if you don't have the look, don't do that. And then we add slices of raclette cheese. We delicately place the rice noodles on top of the cheese. We fold the edges. It's chill. It's too beautiful. As we love ourselves, we'll do a little decoration. This is powder that you find at the Japanese place. The powder you put in the liver room and everything. It almost makes me want to sleep on it. It's done in 15 minutes max. This, atomic strike.",
}


class ResponseWithObjectPercentage(BaseModel):
    """Custom response schema for testing."""

    answer: str = Field(..., description="Answer to the question")
    confidence_score: float = Field(..., ge=0.0, le=1.0, description="Confidence score")
    reasoning: str = Field(..., description="Reasoning behind the answer")
    evidence: List[str] = Field(default_factory=list, description="Supporting evidence")
    object_percentage: Dict[str, float] = Field(
        default_factory=dict, description="Object detection percentages"
    )


# Fixtures imported from conftest.py:
# - real_real_test_video_path: Path to real test video
# - openai_api_key: Check OPENAI_API_KEY availability


@pytest.fixture
def config():
    """Load test-specific VideoRAG configuration."""
    # Load test config from tests/test_config.yml
    test_config_path = Path(__file__).parent / "test_config.yml"
    config = load_video_rag_config(str(test_config_path))
    return config


@pytest.fixture
def mock_transcription_processor():
    """Mock the transcription processor to avoid OpenAI transcription costs."""

    def mock_process(self, video_path: str, video_id: str, **kwargs) -> ProcessorResult:
        """Return mock transcription result."""
        return ProcessorResult(
            processor_name="transcription",
            video_id=video_id,
            success=True,
            data=MOCK_TRANSCRIPT_DATA,
            metadata={
                "audio_extracted": True,
                "translation_performed": True,
            },
        )

    return mock_process


@pytest.mark.slow
class TestVideoRAGE2E:
    """End-to-end tests for VideoRAG with realistic scenarios."""

    def test_basic_videorag_flow_with_default_schema(
        self, real_test_video_path, config, openai_api_key, mock_transcription_processor
    ):
        """Test basic VideoRAG flow with default VideoRAGAnswer schema."""
        # Mock transcription to save costs
        with patch(
            "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor.process",
            mock_transcription_processor,
        ):
            # Create pipeline with real processors (except transcription)
            pipeline = create_pipeline_from_config(config)

            # Initialize VideoRAG with default schema
            with VideoRAG(pipeline, debug=False) as rag:
                # Initialize with test video
                metadata = rag.init(real_test_video_path, num_frames=5)

                # Verify pipeline ran successfully
                assert metadata is not None
                assert metadata.video_id == "video"
                assert len(metadata.results) > 0

                # Verify transcription result
                assert "transcription" in metadata.results
                assert metadata.results["transcription"].success
                assert metadata.results["transcription"].data == MOCK_TRANSCRIPT_DATA

                # Ask a simple question
                answer = rag.ask("Does this video have subtitles?")

                # Verify response has correct schema (VideoRAGAnswer)
                assert isinstance(answer, VideoRAGAnswer)
                assert hasattr(answer, "answer")
                assert hasattr(answer, "confidence_score")

                # Verify answer values
                assert answer.answer in ["yes", "no", "cannot_answer"]
                assert isinstance(answer.confidence_score, (int, float))
                assert 0.0 <= answer.confidence_score <= 1.0

    def test_custom_response_schema(
        self, real_test_video_path, config, openai_api_key, mock_transcription_processor
    ):
        """Test VideoRAG with custom ResponseWithObjectPercentage schema."""
        # Mock transcription to save costs
        with patch(
            "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor.process",
            mock_transcription_processor,
        ):
            # Create pipeline
            pipeline = create_pipeline_from_config(config)

            # Initialize VideoRAG with custom schema
            with VideoRAG(pipeline, output_schema=ResponseWithObjectPercentage, debug=False) as rag:
                # Initialize with test video
                metadata = rag.init(real_test_video_path, num_frames=5)

                # Verify initialization
                assert metadata is not None

                # Ask question requiring custom schema
                answer = rag.ask(
                    "What objects are shown in this video? Give me the average percentage for each object"
                )

                # Verify response has custom schema
                assert isinstance(answer, ResponseWithObjectPercentage)

                # Verify all required fields are present
                assert hasattr(answer, "answer")
                assert hasattr(answer, "confidence_score")
                assert hasattr(answer, "reasoning")
                assert hasattr(answer, "evidence")
                assert hasattr(answer, "object_percentage")

                # Verify field types
                assert isinstance(answer.answer, str)
                assert isinstance(answer.confidence_score, (int, float))
                assert isinstance(answer.reasoning, str)
                assert isinstance(answer.evidence, list)
                assert isinstance(answer.object_percentage, dict)

                # Verify confidence score range
                assert 0.0 <= answer.confidence_score <= 1.0

                # Verify object_percentage contains floats
                for obj, percentage in answer.object_percentage.items():
                    assert isinstance(obj, str)
                    assert isinstance(percentage, (int, float))
                    assert 0.0 <= percentage <= 100.0

    def test_detailed_answer_schema(
        self, real_test_video_path, config, openai_api_key, mock_transcription_processor
    ):
        """Test VideoRAG with built-in DetailedAnswer schema."""
        # Mock transcription to save costs
        with patch(
            "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor.process",
            mock_transcription_processor,
        ):
            # Create pipeline
            pipeline = create_pipeline_from_config(config)

            # Initialize VideoRAG with DetailedAnswer schema
            with VideoRAG(pipeline, output_schema=DetailedAnswer, debug=False) as rag:
                # Initialize with test video
                rag.init(real_test_video_path, num_frames=5)

                # Ask question
                answer = rag.ask("Are there people in this video?")

                # Verify DetailedAnswer schema
                assert isinstance(answer, DetailedAnswer)
                assert hasattr(answer, "answer")
                assert hasattr(answer, "confidence_score")
                assert hasattr(answer, "reasoning")
                assert hasattr(answer, "evidence")

                # Verify types
                assert isinstance(answer.answer, str)
                assert isinstance(answer.confidence_score, (int, float))
                assert isinstance(answer.reasoning, str)
                assert isinstance(answer.evidence, list)

                # Verify reasoning is not empty
                assert len(answer.reasoning) > 0

    def test_multiple_questions_in_session(
        self, real_test_video_path, config, openai_api_key, mock_transcription_processor
    ):
        """Test asking multiple questions in a single VideoRAG session."""
        # Mock transcription to save costs
        with patch(
            "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor.process",
            mock_transcription_processor,
        ):
            # Create pipeline
            pipeline = create_pipeline_from_config(config)

            # Initialize VideoRAG
            with VideoRAG(pipeline, debug=False) as rag:
                # Initialize once
                rag.init(real_test_video_path, num_frames=5)

                # Ask multiple questions
                questions = [
                    "Does this video have subtitles?",
                    "Are there people in this video?",
                    "Is there music in this video?",
                ]

                answers = []
                for question in questions:
                    answer = rag.ask(question)
                    answers.append(answer)

                    # Verify each answer
                    assert isinstance(answer, VideoRAGAnswer)
                    assert answer.answer in ["yes", "no", "cannot_answer"]
                    assert 0.0 <= answer.confidence_score <= 1.0

                # Verify we got all answers
                assert len(answers) == len(questions)

    def test_pipeline_processors_execution(
        self, real_test_video_path, config, openai_api_key, mock_transcription_processor
    ):
        """Test that all expected processors run successfully."""
        # Mock transcription to save costs
        with patch(
            "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor.process",
            mock_transcription_processor,
        ):
            # Create pipeline
            pipeline = create_pipeline_from_config(config)

            # Initialize VideoRAG
            with VideoRAG(pipeline, debug=False) as rag:
                metadata = rag.init(real_test_video_path, num_frames=5)

                # Verify core processors ran
                expected_processors = [
                    "frame_extraction",
                    "transcription",
                    "ocr",
                    "person_detection",
                    "object_detection",
                ]

                for proc in expected_processors:
                    assert proc in metadata.results, f"{proc} should have run"
                    result = metadata.results[proc]
                    assert result.success, f"{proc} should have succeeded"
                    assert result.data is not None, f"{proc} should have data"

    def test_num_frames_parameter_respected(
        self, real_test_video_path, config, openai_api_key, mock_transcription_processor
    ):
        """Test that num_frames parameter is correctly passed to frame extraction."""
        # Mock transcription to save costs
        with patch(
            "mini_videorag.processors.transcription.openai_whisper.OpenAIWhisperProcessor.process",
            mock_transcription_processor,
        ):
            # Create pipeline
            pipeline = create_pipeline_from_config(config)

            # Initialize VideoRAG with specific num_frames
            num_frames_requested = 5
            with VideoRAG(pipeline, debug=False) as rag:
                metadata = rag.init(real_test_video_path, num_frames=num_frames_requested)

                # Verify frame extraction result
                if "frame_extraction" in metadata.results:
                    frame_result = metadata.results["frame_extraction"]
                    if frame_result.success:
                        # Note: actual num_frames might be less due to duplicate removal
                        actual_frames = frame_result.data.get("num_frames", 0)
                        assert actual_frames > 0, "Should have extracted at least 1 frame"
                        assert (
                            actual_frames <= num_frames_requested
                        ), f"Should not exceed {num_frames_requested} frames"
