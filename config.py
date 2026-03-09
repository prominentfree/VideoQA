"""
VideoQA Intelligence System Configuration
配置文件管理系统的各项参数
"""
import os
from pathlib import Path


class VideoQAConfig:
    """主要配置类，管理项目的各项设置"""
    
    def __init__(self):
        # 项目基础路径
        self.PROJECT_ROOT = Path(__file__).parent
        self.DATA_DIR = self.PROJECT_ROOT / "data"
        self.OUTPUT_DIR = self.PROJECT_ROOT / "outputs"
        
        # 视频处理配置
        self.MAX_VIDEO_SIZE_MB = 500
        self.SUPPORTED_FORMATS = [".mp4", ".avi", ".mov", ".mkv", ".webm"]
        
        # 场景变化检测参数
        self.SCENE_CHANGE_THRESHOLD = 0.3
        self.MIN_SCENE_LENGTH = 2  # 秒
        
        # Whisper转录配置
        self.WHISPER_MODEL = "base"
        self.WHISPER_LANGUAGE = "zh"
        self.TARGET_WER = 0.05  # 目标词错率
        
        # 关键帧提取配置
        self.KEYFRAME_INTERVAL = 5  # 秒
        self.FRAME_RESIZE_WIDTH = 224
        self.FRAME_RESIZE_HEIGHT = 224
        
        # 性能配置
        self.USE_GPU = True
        self.BATCH_SIZE = 16
        self.NUM_WORKERS = 4
        
        # 输出格式配置
        self.OUTPUT_FORMAT = "json"
        self.INCLUDE_TIMESTAMPS = True
        self.INCLUDE_CONFIDENCE = True


        
        # LLM API 配置
        # self.api_key = "sk-lrzdujoikqksreegqpdzumdsfgwhmyimqitoseyevsidgpma"
        # self.base_url = "https://api.siliconflow.cn/v1/chat/completions"
        
        self.OPENAI_API_KEY = "sk-lrzdujoikqksreegqpdzumdsfgwhmyimqitoseyevsidgpma"
        self.OPENAI_BASE_URL = "https://api.siliconflow.cn/v1"
        
        # 支持的模型列表
        self.SUPPORTED_MODELS = [
            "Qwen/Qwen2.5-72B-Instruct",
        ]

        # 嵌入模型配置
        self.EMBEDDING_MODEL: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.EMBEDDING_MODEL_CACHE_DIR: str = "/root/autodl-tmp/VideoQA/models/sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.USE_LOCAL_MODELS: bool = True  # 是否使用本地模型
        # self.EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        # self.EMBEDDING_MODEL_CACHE_DIR = "models/sentence_transformers"
        # self.USE_LOCAL_MODELS = False  # 是否使用本地模型


# 创建全局配置实例
config = VideoQAConfig()


def get_config() -> VideoQAConfig:
    """获取配置实例"""
    return config


def ensure_directories():
    """确保必要的目录存在"""
    config.DATA_DIR.mkdir(exist_ok=True)
    config.OUTPUT_DIR.mkdir(exist_ok=True)
    (config.OUTPUT_DIR / "frames").mkdir(exist_ok=True)
    (config.OUTPUT_DIR / "transcripts").mkdir(exist_ok=True)
    (config.OUTPUT_DIR / "metadata").mkdir(exist_ok=True)


if __name__ == "__main__":
    ensure_directories()
    print(f"配置加载成功，项目根路径: {config.PROJECT_ROOT}")