"""Frame extraction processors."""

from mini_videorag.processors.frame_extraction.base import (
    BaseFrameExtractionProcessor,
)
from mini_videorag.processors.frame_extraction.opencv_extractor import (
    OpenCVFrameExtractor,
)

__all__ = [
    "BaseFrameExtractionProcessor",
    "OpenCVFrameExtractor",
]
