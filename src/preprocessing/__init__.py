"""
视频预处理模块
提供视频分段、转录、关键帧提取等功能
"""

from .pipeline import VideoPreprocessingPipeline, MultimodalResult
from .video_processor import VideoProcessor, VideoSegment
from .audio_transcriber import WhisperTranscriber, TranscriptSegment

__all__ = [
    'VideoPreprocessingPipeline',
    'MultimodalResult',
    'VideoProcessor', 
    'VideoSegment',
    'WhisperTranscriber',
    'TranscriptSegment'
]