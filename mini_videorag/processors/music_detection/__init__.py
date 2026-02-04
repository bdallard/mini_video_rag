"""
Music detection processors with pluggable providers.

Use ProcessorFactory to create instances:
    from mini_videorag.processors import ProcessorFactory
    factory = ProcessorFactory()
    music_detection = factory.create("music_detection")
"""

from .base import BaseMusicDetectionProcessor
from .shazam_music_detection import ShazamMusicDetectionProcessor

__all__ = [
    "BaseMusicDetectionProcessor",
    "ShazamMusicDetectionProcessor",
]
