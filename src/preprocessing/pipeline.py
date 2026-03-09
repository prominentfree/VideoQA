"""
多模态视频预处理管道
整合视频处理和音频转录功能，生成标准化输出
"""
import json
import time
from pathlib import Path
from typing import Dict, Any, List, Optional
import logging
from dataclasses import dataclass, asdict

from .video_processor import VideoProcessor, ProcessingResult as VideoResult
from .audio_transcriber import WhisperTranscriber, TranscriptionResult
from config import get_config, ensure_directories

config = get_config()

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class MultimodalResult:
    """多模态处理结果"""
    video_path: str
    video_duration: float
    processing_time: float
    
    # 视频处理结果
    segments: List[Dict]
    keyframes: List[str]
    
    # 转录结果
    transcript_language: str
    transcript_segments: List[Dict]
    full_transcript: str
    
    # 对齐结果
    aligned_segments: List[Dict]
    
    # 元数据
    metadata: Dict[str, Any]
    status: str


class SegmentAligner:
    """视频段与转录文本对齐器"""
    
    def __init__(self):
        self.max_time_diff = 1.0  # 最大时间差容忍度（秒）
    
    def align_segments(self, video_segments: List, transcript_segments: List) -> List[Dict]:
        """
        将视频段与转录段进行时间对齐
        """
        aligned_segments = []
        
        for v_idx, video_seg in enumerate(video_segments):
            # 为每个视频段找到对应的转录文本
            matching_transcripts = []
            
            for t_seg in transcript_segments:
                # 检查时间重叠
                v_start, v_end = video_seg.start_time, video_seg.end_time
                t_start, t_end = t_seg.start, t_seg.end
                
                # 计算重叠区间
                overlap_start = max(v_start, t_start)
                overlap_end = min(v_end, t_end)
                overlap_duration = max(0, overlap_end - overlap_start)
                
                # 如果有足够的重叠，认为是匹配的
                if overlap_duration > 0.5:  # 至少0.5秒重叠
                    matching_transcripts.append({
                        "start": t_seg.start,
                        "end": t_seg.end,
                        "text": t_seg.text,
                        "confidence": t_seg.confidence,
                        "overlap_duration": overlap_duration
                    })
            
            # 合并匹配的转录文本
            combined_text = " ".join([t["text"] for t in matching_transcripts])
            avg_confidence = sum([t["confidence"] for t in matching_transcripts]) / len(matching_transcripts) if matching_transcripts else 0.0
            
            aligned_segment = {
                "segment_id": v_idx,
                "start_time": video_seg.start_time,
                "end_time": video_seg.end_time,
                "duration": video_seg.end_time - video_seg.start_time,
                "keyframe_path": getattr(video_seg, 'keyframe_path', None),
                "transcript_text": combined_text,
                "transcript_confidence": avg_confidence,
                "matching_transcripts": len(matching_transcripts),
                "video_confidence": getattr(video_seg, 'confidence', 0.0)
            }
            
            aligned_segments.append(aligned_segment)
        
        logger.info(f"完成段对齐，共 {len(aligned_segments)} 个对齐段")
        return aligned_segments


class VideoPreprocessingPipeline:
    """主要的视频预处理管道类"""
    
    def __init__(self):
        self.video_processor = VideoProcessor()
        self.transcriber = WhisperTranscriber()
        self.aligner = SegmentAligner()
        
        # 确保输出目录存在
        ensure_directories()
    
    def validate_input(self, video_path: str) -> bool:
        """验证输入视频文件"""
        if not Path(video_path).exists():
            logger.error(f"视频文件不存在: {video_path}")
            return False
        
        if not self.video_processor.validate_video(video_path):
            return False
        
        return True
    
    def process_video(self, video_path: str, output_dir: str = None) -> MultimodalResult:
        """
        处理单个视频文件的完整管道
        """
        start_time = time.time()
        
        if output_dir is None:
            output_dir = str(config.OUTPUT_DIR)
        
        # 验证输入
        if not self.validate_input(video_path):
            return MultimodalResult(
                video_path=video_path,
                video_duration=0,
                processing_time=0,
                segments=[],
                keyframes=[],
                transcript_language="",
                transcript_segments=[],
                full_transcript="",
                aligned_segments=[],
                metadata={},
                status="validation_failed"
            )
        
        try:
            logger.info(f"开始处理视频: {video_path}")
            
            # 步骤1: 视频预处理
            logger.info("步骤1: 视频场景分段与关键帧提取")
            video_result = self.video_processor.process_video(video_path, output_dir)
            
            if video_result.status != "success":
                logger.error(f"视频处理失败: {video_result.status}")
                return self._create_failed_result(video_path, "video_processing_failed")
            
            # 步骤2: 音频转录
            logger.info("步骤2: 音频转录处理")
            transcript_result = self.transcriber.transcribe_video(video_path, output_dir)
            
            if transcript_result.status != "success":
                logger.error(f"转录处理失败: {transcript_result.status}")
                return self._create_failed_result(video_path, "transcription_failed")
            
            # 步骤3: 时间对齐
            logger.info("步骤3: 视频段与转录对齐")
            aligned_segments = self.aligner.align_segments(
                video_result.segments, 
                transcript_result.segments
            )
            
            # 步骤4: 生成结果
            processing_time = time.time() - start_time
            
            # 转换视频段为字典格式
            video_segments_dict = [
                {
                    "start_time": seg.start_time,
                    "end_time": seg.end_time,
                    "confidence": seg.confidence,
                    "keyframe_path": seg.keyframe_path
                }
                for seg in video_result.segments
            ]
            
            # 转换转录段为字典格式
            transcript_segments_dict = [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "confidence": seg.confidence,
                    "language": seg.language
                }
                for seg in transcript_result.segments
            ]
            
            # 生成元数据
            metadata = self._generate_metadata(video_result, transcript_result, processing_time)
            
            result = MultimodalResult(
                video_path=video_path,
                video_duration=video_result.duration,
                processing_time=processing_time,
                segments=video_segments_dict,
                keyframes=video_result.keyframes,
                transcript_language=transcript_result.language,
                transcript_segments=transcript_segments_dict,
                full_transcript=transcript_result.full_text,
                aligned_segments=aligned_segments,
                metadata=metadata,
                status="success"
            )
            
            # 保存结果
            self.save_result(result, output_dir)
            
            logger.info(f"视频处理完成，总耗时: {processing_time:.2f}s")
            return result
            
        except Exception as e:
            logger.error(f"管道处理失败: {e}")
            return self._create_failed_result(video_path, f"pipeline_error: {str(e)}")
    
    def _create_failed_result(self, video_path: str, error_msg: str) -> MultimodalResult:
        """创建失败结果"""
        return MultimodalResult(
            video_path=video_path,
            video_duration=0,
            processing_time=0,
            segments=[],
            keyframes=[],
            transcript_language="",
            transcript_segments=[],
            full_transcript="",
            aligned_segments=[],
            metadata={"error": error_msg},
            status=error_msg
        )
    
    def _generate_metadata(self, video_result: VideoResult, 
                          transcript_result: TranscriptionResult, 
                          total_time: float) -> Dict[str, Any]:
        """生成处理元数据"""
        return {
            "processing_timestamp": time.time(),
            "total_processing_time": total_time,
            "video_processing_time": video_result.processing_time,
            "transcript_processing_time": transcript_result.processing_time,
            "video_segments_count": len(video_result.segments),
            "transcript_segments_count": len(transcript_result.segments),
            "keyframes_count": len(video_result.keyframes),
            "transcript_language": transcript_result.language,
            "config": {
                "whisper_model": config.WHISPER_MODEL,
                "scene_threshold": config.SCENE_CHANGE_THRESHOLD,
                "keyframe_interval": config.KEYFRAME_INTERVAL
            }
        }
    
    def save_result(self, result: MultimodalResult, output_dir: str):
        """保存处理结果到JSON文件"""
        output_path = Path(output_dir) / "metadata"
        output_path.mkdir(exist_ok=True)
        
        video_name = Path(result.video_path).stem
        result_file = output_path / f"{video_name}_multimodal_result.json"
        
        # 转换为可序列化的字典
        result_dict = asdict(result)
        
        with open(result_file, 'w', encoding='utf-8') as f:
            json.dump(result_dict, f, ensure_ascii=False, indent=2)
        
        logger.info(f"处理结果已保存: {result_file}")
    
    def batch_process(self, video_paths: List[str], output_dir: str = None) -> List[MultimodalResult]:
        """批量处理多个视频文件"""
        results = []
        
        logger.info(f"开始批量处理 {len(video_paths)} 个视频文件")
        
        for i, video_path in enumerate(video_paths, 1):
            logger.info(f"处理进度: {i}/{len(video_paths)} - {video_path}")
            
            result = self.process_video(video_path, output_dir)
            results.append(result)
            
            # 简单的进度报告
            success_count = sum(1 for r in results if r.status == "success")
            logger.info(f"当前成功率: {success_count}/{i} ({success_count/i*100:.1f}%)")
        
        logger.info(f"批量处理完成，成功: {success_count}/{len(video_paths)}")
        return results


def main():
    """测试主函数"""
    pipeline = VideoPreprocessingPipeline()
    
    # 测试单个视频处理
    test_video = "test_video.mp4"
    if Path(test_video).exists():
        result = pipeline.process_video(test_video)
        
        print(f"处理状态: {result.status}")
        print(f"视频时长: {result.video_duration:.2f}s")
        print(f"处理时间: {result.processing_time:.2f}s")
        print(f"视频段数: {len(result.segments)}")
        print(f"转录段数: {len(result.transcript_segments)}")
        print(f"对齐段数: {len(result.aligned_segments)}")
        print(f"转录语言: {result.transcript_language}")
        print(f"转录文本长度: {len(result.full_transcript)}")
    else:
        print("测试视频文件不存在，请提供有效的视频文件进行测试")


if __name__ == "__main__":
    main()