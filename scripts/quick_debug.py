"""
Quick debug script for VideoRAG with LanceDB inspection.

Usage:
    python scripts/quick_debug.py --video_path <path_to_video>
    python scripts/quick_debug.py -v <path_to_video>
"""
import argparse
import sys
from pathlib import Path
from typing import Any, Dict, List, Union

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from pydantic import BaseModel, Field

from mini_videorag.core.video_rag import VideoRAG
from mini_videorag.types import VideoRAGSessionConfig
from mini_videorag.utils.config_loader import (
    create_pipeline_from_config,
    load_video_rag_config,
)


class ResponseWithObjectPercentage(BaseModel):
    """Custom output schema with object detection percentages."""

    answer: str = Field(..., description="Answer: yes/no/cannot_answer")
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence 0.0-1.0 based on evidence (subtitles, objects, people, etc.)",
    )
    reasoning: str = Field(..., description="Step-by-step explanation")
    evidence: List[Union[str, Dict[str, Any]]] = Field(
        ...,
        description="Evidence from LanceDB metadata (subtitles, detections, etc.)",
    )
    object_percentage: Dict[str, float] = Field(
        default_factory=dict,
        description="Object percentages 0.0-1.0 from detection results",
    )


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Quick debug script for VideoRAG with LanceDB inspection.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-v",
        "--video_path",
        type=str,
        default="tests/data/test_subtitle_person_foods.mp4",
        help="Path to the video file to process (default: tests/data/test_subtitle_person_foods.mp4)",
    )
    return parser.parse_args()


def main():
    """Main execution function."""
    args = parse_args()
    video = args.video_path

    print(f"\nVideo: {video}")
    print("Loading configuration...")
    
    config = load_video_rag_config("tests/test_config.yml")
    pipeline = create_pipeline_from_config(config)

    session_config = VideoRAGSessionConfig(
        vlm_model="openai/gpt-4o-mini",
        similarity_top_k=5,
        chunk_size=1500,
        chunk_overlap=300,
        enable_subtitle_check=True,
    )

    with VideoRAG(
        pipeline,
        output_schema=ResponseWithObjectPercentage,
        session_config=session_config,
        debug=True
    ) as rag:
        print("Processing video...")
        rag.init(video, num_frames=5)
        print("Done.\n")

        # some tests questions
        questions = [
            "Are people visible in this video?",
            "Is there any subtitle in this video?",
            "What objects are shown in this video? Give me the average percentage for each object"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\nQ{i}: {question}")
            answer = rag.ask(question)
            _print_answer(answer)

        # Debug info
        print(f"\n\nDebug directory: {rag.root_dir.name}")
        print(f"Inspect with: python scripts/inspect_lancedb.py {rag.root_dir.name}")


def _print_answer(answer: ResponseWithObjectPercentage):
    print(f"Answer: {answer.answer} (confidence: {answer.confidence_score:.2f})")
    print(f"Reasoning: {answer.reasoning}")
    
    if answer.evidence:
        print(f"Evidence: {len(answer.evidence)} item(s)")
        for evidence_item in answer.evidence:
            if isinstance(evidence_item, dict):
                evidence_str = str(evidence_item)
            else:
                evidence_str = evidence_item
            print(f"  - {evidence_str}")
    
    if answer.object_percentage:
        print("Object percentages:")
        for obj, pct in list(answer.object_percentage.items())[:5]:
            print(f"  {obj}: {pct:.1%}")


if __name__ == "__main__":
    main()
