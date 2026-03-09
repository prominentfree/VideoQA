"""
音频转录模块
使用Whisper进行高质量的音频转文本转换
"""
import whisper
import torch
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging
from dataclasses import dataclass
import json

from config import get_config

config = get_config()

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class TranscriptSegment:
    """转录片段数据结构"""
    start: float
    end: float
    text: str
    confidence: float = 0.0
    language: str = ""


@dataclass
class TranscriptionResult:
    """转录结果数据结构"""
    audio_path: str
    language: str
    segments: List[TranscriptSegment]
    full_text: str
    processing_time: float
    word_error_rate: Optional[float] = None
    status: str = "success"


class WhisperTranscriber:
    """Whisper音频转录器"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.WHISPER_MODEL
        self.device = "cuda" if config.USE_GPU and torch.cuda.is_available() else "cpu"
        self.model = None
        self.target_language = config.WHISPER_LANGUAGE
        
        logger.info(f"初始化Whisper转录器: 模型={self.model_name}, 设备={self.device}")
        
    def load_model(self):
        """延迟加载Whisper模型"""
        if self.model is None:
            try:
                logger.info(f"加载Whisper模型: {self.model_name}")
                self.model = whisper.load_model(self.model_name, device=self.device)
                logger.info("模型加载成功")
            except Exception as e:
                logger.error(f"模型加载失败: {e}")
                raise
    
    def extract_audio_from_video(self, video_path: str, output_dir: str) -> str:
        """从视频中提取音频"""
        import subprocess
        
        video_file = Path(video_path)
        audio_file = Path(output_dir) / "audio" / f"{video_file.stem}.wav"
        audio_file.parent.mkdir(exist_ok=True)
        
        try:
            # 使用直接的 ffmpeg 命令行调用，避免 ffmpeg-python 的兼容性问题
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-acodec', 'pcm_s16le',
                '-ac', '1',
                '-ar', '16000',
                '-y',  # 覆盖输出文件
                str(audio_file)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            logger.info(f"音频提取完成: {audio_file}")
            return str(audio_file)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"音频提取失败: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"音频提取失败: {e}")
            raise
    
    def extract_audio_with_subprocess(self, video_path: str, output_dir: str) -> str:
        """使用 subprocess 调用 ffmpeg 提取音频"""
        import subprocess
        
        video_file = Path(video_path)
        audio_file = Path(output_dir) / "audio" / f"{video_file.stem}.wav"
        audio_file.parent.mkdir(exist_ok=True)
        
        try:
            # 使用直接的 ffmpeg 命令行调用
            cmd = [
                'ffmpeg',
                '-i', str(video_path),
                '-acodec', 'pcm_s16le',
                '-ac', '1',
                '-ar', '16000',
                '-y',  # 覆盖输出文件
                str(audio_file)
            ]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            
            logger.info(f"音频提取完成: {audio_file}")
            return str(audio_file)
            
        except subprocess.CalledProcessError as e:
            logger.error(f"音频提取失败: {e.stderr}")
            raise
        except Exception as e:
            logger.error(f"音频提取失败: {e}")
            raise
    
    def clean_transcript_text(self, text: str) -> str:
        """清理转录文本"""
        # 移除多余的空格和换行
        text = " ".join(text.split())
        
        # 修复常见的转录错误（这里可以根据实际情况扩展）
        replacements = {
            "嗯嗯": "",
            "啊啊": "",
            "呃呃": "",
            "  ": " ",  # 双空格替换为单空格
        }
        
        for old, new in replacements.items():
            text = text.replace(old, new)
        
        return text.strip()
    
    def calculate_confidence_score(self, segments: List[Dict]) -> float:
        """计算整体置信度分数"""
        if not segments:
            return 0.0
            
        # 基于Whisper的内部置信度计算平均值
        confidences = []
        for segment in segments:
            # Whisper没有直接的置信度，我们基于其他指标估算
            # 这里使用文本长度和停顿时间作为置信度指标
            duration = segment.get('end', 0) - segment.get('start', 0)
            text_length = len(segment.get('text', '').strip())
            
            if duration > 0 and text_length > 0:
                # 基于语速计算置信度（正常语速约为每秒2-3个字）
                speech_rate = text_length / duration
                confidence = min(1.0, speech_rate / 3.0)  # 归一化到[0,1]
                confidences.append(confidence)
        
        return sum(confidences) / len(confidences) if confidences else 0.0
    
    def transcribe_audio(self, audio_path: str) -> TranscriptionResult:
        """转录音频文件"""
        start_time = time.time()
        
        # 确保模型已加载
        self.load_model()
        
        try:
            logger.info(f"开始转录音频: {audio_path}")
            
            # 执行转录 - 在CUDA环境下禁用word_timestamps以避免Triton兼容性问题
            use_word_timestamps = False if self.device == "cuda" else True
            result = self.model.transcribe(
                audio_path,
                language=self.target_language,
                verbose=False,
                word_timestamps=use_word_timestamps
            )
            
            # 处理结果
            segments = []
            for segment in result.get('segments', []):
                cleaned_text = self.clean_transcript_text(segment['text'])
                if cleaned_text:  # 只保留非空文本
                    segments.append(TranscriptSegment(
                        start=segment['start'],
                        end=segment['end'],
                        text=cleaned_text,
                        confidence=self.calculate_confidence_score([segment]),
                        language=result.get('language', self.target_language)
                    ))
            
            # 生成完整文本
            full_text = " ".join([seg.text for seg in segments])
            full_text = self.clean_transcript_text(full_text)
            
            processing_time = time.time() - start_time
            
            # 计算整体置信度
            overall_confidence = self.calculate_confidence_score(result.get('segments', []))
            
            logger.info(f"转录完成，耗时: {processing_time:.2f}s, 置信度: {overall_confidence:.2f}")
            
            return TranscriptionResult(
                audio_path=audio_path,
                language=result.get('language', self.target_language),
                segments=segments,
                full_text=full_text,
                processing_time=processing_time,
                word_error_rate=None,  # 需要参考文本才能计算WER
                status="success"
            )
            
        except Exception as e:
            logger.error(f"转录失败: {e}")
            return TranscriptionResult(
                audio_path=audio_path,
                language="",
                segments=[],
                full_text="",
                processing_time=time.time() - start_time,
                status=f"failed: {str(e)}"
            )
    
    def transcribe_video(self, video_path: str, output_dir: str = None) -> TranscriptionResult:
        """直接转录视频文件"""
        if output_dir is None:
            output_dir = str(config.OUTPUT_DIR)
        
        try:
            # 提取音频
            audio_path = self.extract_audio_from_video(video_path, output_dir)
            
            # 转录音频
            result = self.transcribe_audio(audio_path)
            
            # 保存转录结果
            self.save_transcription(result, output_dir)
            
            return result
            
        except Exception as e:
            logger.error(f"视频转录失败: {e}")
            return TranscriptionResult(
                audio_path=video_path,
                language="",
                segments=[],
                full_text="",
                processing_time=0,
                status=f"failed: {str(e)}"
            )
    
    def save_transcription(self, result: TranscriptionResult, output_dir: str):
        """保存转录结果到文件"""
        if result.status != "success":
            return
            
        output_path = Path(output_dir) / "transcripts"
        output_path.mkdir(exist_ok=True)
        
        audio_name = Path(result.audio_path).stem
        
        # 保存JSON格式
        json_file = output_path / f"{audio_name}_transcript.json"
        transcript_data = {
            "audio_path": result.audio_path,
            "language": result.language,
            "processing_time": result.processing_time,
            "full_text": result.full_text,
            "segments": [
                {
                    "start": seg.start,
                    "end": seg.end,
                    "text": seg.text,
                    "confidence": seg.confidence
                }
                for seg in result.segments
            ]
        }
        
        with open(json_file, 'w', encoding='utf-8') as f:
            json.dump(transcript_data, f, ensure_ascii=False, indent=2)
        
        # 保存SRT格式（字幕文件）
        srt_file = output_path / f"{audio_name}_transcript.srt"
        self.save_srt_format(result.segments, srt_file)
        
        # 保存纯文本格式
        txt_file = output_path / f"{audio_name}_transcript.txt"
        with open(txt_file, 'w', encoding='utf-8') as f:
            f.write(result.full_text)
        
        logger.info(f"转录结果已保存: {json_file}")
    
    def save_srt_format(self, segments: List[TranscriptSegment], output_file: str):
        """保存为SRT字幕格式"""
        with open(output_file, 'w', encoding='utf-8') as f:
            for i, segment in enumerate(segments, 1):
                start_time = self.format_timestamp(segment.start)
                end_time = self.format_timestamp(segment.end)
                
                f.write(f"{i}\n")
                f.write(f"{start_time} --> {end_time}\n")
                f.write(f"{segment.text}\n\n")
    
    def format_timestamp(self, seconds: float) -> str:
        """格式化时间戳为SRT格式"""
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        secs = int(seconds % 60)
        millisecs = int((seconds % 1) * 1000)
        
        return f"{hours:02d}:{minutes:02d}:{secs:02d},{millisecs:03d}"


def main():
    """测试函数"""
    transcriber = WhisperTranscriber()
    
    # 测试音频转录
    test_audio = "test_audio.wav"
    if Path(test_audio).exists():
        result = transcriber.transcribe_audio(test_audio)
        print(f"转录状态: {result.status}")
        print(f"语言: {result.language}")
        print(f"文本长度: {len(result.full_text)}")
        print(f"片段数量: {len(result.segments)}")
        print(f"处理时间: {result.processing_time:.2f}s")


if __name__ == "__main__":
    main()