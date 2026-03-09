"""
视频预处理模块
实现场景变化检测、关键帧提取等功能
"""
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import logging
from dataclasses import dataclass
import time

from config import get_config

config = get_config()

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class VideoSegment:
    """视频片段数据结构"""
    start_time: float
    end_time: float
    frame_indices: List[int]
    keyframe_path: Optional[str] = None
    confidence: float = 0.0


@dataclass
class ProcessingResult:
    """处理结果数据结构"""
    video_path: str
    duration: float
    segments: List[VideoSegment]
    keyframes: List[str]
    processing_time: float
    status: str


class SceneChangeDetector:
    """场景变化检测器，基于直方图差异检测场景切换"""
    
    def __init__(self, threshold: float = None):
        self.threshold = threshold or config.SCENE_CHANGE_THRESHOLD
        self.min_scene_length = config.MIN_SCENE_LENGTH
        
    def calculate_frame_diff(self, frame1: np.ndarray, frame2: np.ndarray) -> float:
        """计算两帧之间的差异度"""
        # 转换为HSV色彩空间，对光照变化更稳定
        hsv1 = cv2.cvtColor(frame1, cv2.COLOR_BGR2HSV)
        hsv2 = cv2.cvtColor(frame2, cv2.COLOR_BGR2HSV)
        
        # 计算直方图
        hist1 = cv2.calcHist([hsv1], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        hist2 = cv2.calcHist([hsv2], [0, 1, 2], None, [50, 60, 60], [0, 180, 0, 256, 0, 256])
        
        # 使用巴氏距离计算相似度
        similarity = cv2.compareHist(hist1, hist2, cv2.HISTCMP_BHATTACHARYYA)
        return similarity
    
    def detect_scene_changes(self, video_path: str) -> List[Tuple[int, float]]:
        """
        检测视频中的场景变化点
        返回: [(帧索引, 变化强度), ...]
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        scene_changes = []
        prev_frame = None
        frame_count = 0
        
        logger.info(f"开始场景变化检测: {video_path}")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
                
            # 降采样提升处理速度
            frame_small = cv2.resize(frame, (320, 240))
            
            if prev_frame is not None:
                diff = self.calculate_frame_diff(prev_frame, frame_small)
                
                # 检查是否超过阈值且满足最小间隔
                if diff > self.threshold:
                    time_stamp = frame_count / fps
                    # 确保场景间隔大于最小长度
                    if not scene_changes or (time_stamp - scene_changes[-1][1]) > self.min_scene_length:
                        scene_changes.append((frame_count, time_stamp))
                        logger.debug(f"检测到场景变化: 帧{frame_count}, 时间{time_stamp:.2f}s, 强度{diff:.3f}")
            
            prev_frame = frame_small
            frame_count += 1
        
        cap.release()
        logger.info(f"场景检测完成，共发现 {len(scene_changes)} 个场景变化点")
        return scene_changes


class KeyframeExtractor:
    """关键帧提取器"""
    
    def __init__(self):
        self.interval = config.KEYFRAME_INTERVAL
        self.resize_width = config.FRAME_RESIZE_WIDTH
        self.resize_height = config.FRAME_RESIZE_HEIGHT
        
    def extract_keyframes(self, video_path: str, segments: List[VideoSegment], 
                         output_dir: str) -> Dict[int, str]:
        """
        为每个视频段提取关键帧
        返回: {段索引: 关键帧文件路径}
        """
        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        
        keyframe_paths = {}
        video_name = Path(video_path).stem
        
        logger.info(f"开始提取关键帧，共 {len(segments)} 个片段")
        
        for seg_idx, segment in enumerate(segments):
            # 计算段中心的帧索引
            center_time = (segment.start_time + segment.end_time) / 2
            center_frame = int(center_time * fps)
            
            # 定位到中心帧
            cap.set(cv2.CAP_PROP_POS_FRAMES, center_frame)
            ret, frame = cap.read()
            
            if ret:
                # 调整帧大小
                resized_frame = cv2.resize(frame, (self.resize_width, self.resize_height))
                
                # 保存关键帧
                keyframe_name = f"{video_name}_segment_{seg_idx:03d}_keyframe.jpg"
                keyframe_path = Path(output_dir) / "frames" / keyframe_name
                keyframe_path.parent.mkdir(exist_ok=True)
                
                cv2.imwrite(str(keyframe_path), resized_frame)
                keyframe_paths[seg_idx] = str(keyframe_path)
                
                # 更新段信息
                segment.keyframe_path = str(keyframe_path)
                
                logger.debug(f"提取关键帧: 段{seg_idx}, 时间{center_time:.2f}s")
        
        cap.release()
        logger.info(f"关键帧提取完成，共提取 {len(keyframe_paths)} 帧")
        return keyframe_paths


class VideoProcessor:
    """主要的视频处理类，协调各个组件"""
    
    def __init__(self):
        self.scene_detector = SceneChangeDetector()
        self.keyframe_extractor = KeyframeExtractor()
        
    def validate_video(self, video_path: str) -> bool:
        """验证视频文件是否有效"""
        video_file = Path(video_path)
        
        if not video_file.exists():
            logger.error(f"视频文件不存在: {video_path}")
            return False
            
        if video_file.suffix.lower() not in config.SUPPORTED_FORMATS:
            logger.error(f"不支持的视频格式: {video_file.suffix}")
            return False
            
        # 检查文件大小
        size_mb = video_file.stat().st_size / (1024 * 1024)
        if size_mb > config.MAX_VIDEO_SIZE_MB:
            logger.error(f"视频文件过大: {size_mb:.1f}MB > {config.MAX_VIDEO_SIZE_MB}MB")
            return False
            
        return True
    
    def create_segments_from_scenes(self, video_duration: float, 
                                  scene_changes: List[Tuple[int, float]]) -> List[VideoSegment]:
        """根据场景变化点创建视频段"""
        segments = []
        
        # 如果没有检测到场景变化，创建单个段
        if not scene_changes:
            segments.append(VideoSegment(
                start_time=0.0,
                end_time=video_duration,
                frame_indices=[],
                confidence=1.0
            ))
            return segments
        
        # 创建第一个段
        if scene_changes[0][1] > 0:
            segments.append(VideoSegment(
                start_time=0.0,
                end_time=scene_changes[0][1],
                frame_indices=[],
                confidence=0.8
            ))
        
        # 创建中间段
        for i in range(len(scene_changes) - 1):
            segments.append(VideoSegment(
                start_time=scene_changes[i][1],
                end_time=scene_changes[i + 1][1],
                frame_indices=[],
                confidence=0.9
            ))
        
        # 创建最后一个段
        segments.append(VideoSegment(
            start_time=scene_changes[-1][1],
            end_time=video_duration,
            frame_indices=[],
            confidence=0.8
        ))
        
        return segments
    
    def process_video(self, video_path: str, output_dir: str = None) -> ProcessingResult:
        """
        处理单个视频文件的主要入口函数
        """
        start_time = time.time()
        
        # 验证输入
        if not self.validate_video(video_path):
            return ProcessingResult(
                video_path=video_path,
                duration=0,
                segments=[],
                keyframes=[],
                processing_time=0,
                status="failed_validation"
            )
        
        if output_dir is None:
            output_dir = str(config.OUTPUT_DIR)
        
        try:
            # 获取视频基本信息
            cap = cv2.VideoCapture(video_path)
            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            duration = frame_count / fps
            cap.release()
            
            logger.info(f"处理视频: {video_path}, 时长: {duration:.2f}s")
            
            # 检测场景变化
            scene_changes = self.scene_detector.detect_scene_changes(video_path)
            
            # 创建视频段
            segments = self.create_segments_from_scenes(duration, scene_changes)
            
            # 提取关键帧
            keyframe_paths = self.keyframe_extractor.extract_keyframes(
                video_path, segments, output_dir
            )
            
            processing_time = time.time() - start_time
            
            # 检查性能指标
            processing_ratio = processing_time / duration
            if processing_ratio > 0.2:  # 目标是小于20%
                logger.warning(f"处理时间比例较高: {processing_ratio:.2f}")
            
            logger.info(f"视频处理完成，耗时: {processing_time:.2f}s")
            
            return ProcessingResult(
                video_path=video_path,
                duration=duration,
                segments=segments,
                keyframes=list(keyframe_paths.values()),
                processing_time=processing_time,
                status="success"
            )
            
        except Exception as e:
            logger.error(f"视频处理失败: {e}")
            return ProcessingResult(
                video_path=video_path,
                duration=0,
                segments=[],
                keyframes=[],
                processing_time=time.time() - start_time,
                status=f"failed: {str(e)}"
            )


def main():
    """测试函数"""
    processor = VideoProcessor()
    
    # 这里可以添加测试视频路径
    test_video = "test_video.mp4"
    if Path(test_video).exists():
        result = processor.process_video(test_video)
        print(f"处理结果: {result.status}")
        print(f"视频时长: {result.duration:.2f}s")
        print(f"分段数量: {len(result.segments)}")
        print(f"关键帧数量: {len(result.keyframes)}")


if __name__ == "__main__":
    main()