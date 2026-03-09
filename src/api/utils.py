
import os
import hashlib
import mimetypes
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
import logging

from fastapi import HTTPException, UploadFile
import magic

logger = logging.getLogger(__name__)

class FileValidator:

    # 支持的视频格式和对应的MIME类型
    SUPPORTED_VIDEO_FORMATS = {
        '.mp4': ['video/mp4', 'video/x-mp4'],
        '.avi': ['video/avi', 'video/x-msvideo'],
        '.mov': ['video/quicktime', 'video/x-quicktime'],
        '.mkv': ['video/x-matroska', 'video/mkv'],
        '.webm': ['video/webm'],
        '.wmv': ['video/x-ms-wmv'],
        '.flv': ['video/x-flv'],
        '.m4v': ['video/x-m4v']
    }
    
    MAX_FILE_SIZE = 500 * 1024 * 1024  # 500MB
    # MIN_FILE_SIZE = 1024 *3 # 3KB
    MIN_FILE_SIZE = 1024

    @classmethod
    def validate_video_file(cls, file: UploadFile) -> Tuple[bool, str]:
        """验证视频文件"""
        try:
            # 检查文件名
            if not file.filename:
                return False, "文件名不能为空"
            
            # 检查文件扩展名
            file_ext = Path(file.filename).suffix.lower()
            if file_ext not in cls.SUPPORTED_VIDEO_FORMATS:
                supported_formats = ', '.join(cls.SUPPORTED_VIDEO_FORMATS.keys())
                return False, f"不支持的视频格式。支持的格式: {supported_formats}"
            
            # 检查文件大小
            if hasattr(file, 'size'):
                if file.size > cls.MAX_FILE_SIZE:
                    return False, f"文件过大，最大支持 {cls.MAX_FILE_SIZE // (1024*1024)}MB"
                
                if file.size < cls.MIN_FILE_SIZE:
                    return False, f"文件过小，最小需要 {cls.MIN_FILE_SIZE}字节"
            
            return True, "文件验证通过"
            
        except Exception as e:
            logger.error(f"文件验证异常: {e}")
            return False, f"文件验证失败: {str(e)}"
    
    @classmethod
    def validate_mime_type(cls, file_path: str) -> Tuple[bool, str]:
        """验证文件MIME类型"""
        try:
            # 使用python-magic检测真实文件类型
            if hasattr(magic, 'Magic'):
                m = magic.Magic(mime=True)
                mime_type = m.from_file(file_path)
            else:
                mime_type, _ = mimetypes.guess_type(file_path)
            
            if not mime_type:
                return False, "无法检测文件类型"
            
            # 检查是否为支持的视频类型
            for ext, supported_mimes in cls.SUPPORTED_VIDEO_FORMATS.items():
                if mime_type in supported_mimes:
                    return True, f"检测到视频格式: {mime_type}"
            
            return False, f"不支持的文件类型: {mime_type}"
            
        except Exception as e:
            logger.warning(f"MIME类型检测失败: {e}")
            # 如果MIME检测失败，仅依赖扩展名验证
            return True, "MIME检测失败，使用扩展名验证"


class ResponseFormatter:
    """响应格式化器"""
    
    @staticmethod
    def format_error_response(error_code: str, message: str, details: Optional[Dict] = None) -> Dict:
        """格式化错误响应"""
        response = {
            "success": False,
            "error_code": error_code,
            "message": message,
            "timestamp": datetime.now().isoformat()
        }
        
        if details:
            response["details"] = details
        
        return response
    
    @staticmethod
    def format_success_response(data: Any, message: str = "操作成功") -> Dict:
        """格式化成功响应"""
        from datetime import datetime
        return {
            "success": True,
            "message": message,
            "data": data,
            "timestamp": datetime.now().isoformat()
        }
    
    @staticmethod
    def format_processing_status(job_id: str, status: str, progress: float, 
                                message: str, **kwargs) -> Dict:
        """格式化处理状态响应"""
        from datetime import datetime
        response = {
            "job_id": job_id,
            "status": status,
            "progress": progress,
            "message": message,
            "timestamp": datetime.now().isoformat()
        }
        
        # 添加额外信息
        for key, value in kwargs.items():
            if value is not None:
                response[key] = value
        
        return response


class FileManager:
    """文件管理器"""
    
    def __init__(self, base_dir: str):
        self.base_dir = Path(base_dir)
        self.base_dir.mkdir(exist_ok=True)
    
    def save_upload_file(self, file: UploadFile, job_id: str) -> Path:
        """保存上传文件"""
        # 创建安全的文件名
        safe_filename = self.sanitize_filename(file.filename)
        file_path = self.base_dir / "uploads" / f"{job_id}_{safe_filename}"
        
        # 确保目录存在
        file_path.parent.mkdir(exist_ok=True)
        
        # 保存文件
        try:
            with open(file_path, "wb") as buffer:
                import shutil
                shutil.copyfileobj(file.file, buffer)
            
            logger.info(f"文件保存成功: {file_path}")
            return file_path
            
        except Exception as e:
            logger.error(f"文件保存失败: {e}")
            # 清理失败的文件
            if file_path.exists():
                file_path.unlink()
            raise
    
    @staticmethod
    def sanitize_filename(filename: str) -> str:
        """清理文件名，移除危险字符"""
        # 移除路径分隔符和其他危险字符
        dangerous_chars = ['/', '\\', '..', '<', '>', ':', '"', '|', '?', '*']
        safe_name = filename
        
        for char in dangerous_chars:
            safe_name = safe_name.replace(char, '_')
        
        # 限制文件名长度
        if len(safe_name) > 200:
            name_part = Path(safe_name).stem[:150]
            ext_part = Path(safe_name).suffix
            safe_name = f"{name_part}{ext_part}"
        
        return safe_name
    
    def get_file_hash(self, file_path: Path) -> str:
        """计算文件MD5哈希"""
        hash_md5 = hashlib.md5()
        try:
            with open(file_path, "rb") as f:
                for chunk in iter(lambda: f.read(4096), b""):
                    hash_md5.update(chunk)
            return hash_md5.hexdigest()
        except Exception as e:
            logger.error(f"计算文件哈希失败: {e}")
            return ""
    
    def cleanup_old_files(self, days: int = 7):
        """清理指定天数之前的文件"""
        import time
        cutoff_time = time.time() - (days * 24 * 3600)
        
        cleanup_count = 0
        for file_path in self.base_dir.rglob("*"):
            if file_path.is_file():
                try:
                    if file_path.stat().st_mtime < cutoff_time:
                        file_path.unlink()
                        cleanup_count += 1
                        logger.info(f"清理旧文件: {file_path}")
                except Exception as e:
                    logger.warning(f"清理文件失败 {file_path}: {e}")
        
        logger.info(f"清理完成，共删除 {cleanup_count} 个文件")
        return cleanup_count


class APIMetrics:
    """API指标收集器"""
    
    def __init__(self):
        self.metrics = {
            "total_requests": 0,
            "upload_requests": 0,
            "question_requests": 0,
            "error_count": 0,
            "avg_response_time": 0.0,
            "active_jobs": 0,
            "completed_jobs": 0,
            "failed_jobs": 0
        }
        self.response_times = []
    
    def record_request(self, endpoint: str, response_time: float, success: bool = True):
        """记录请求指标"""
        self.metrics["total_requests"] += 1
        
        if endpoint == "/api/upload":
            self.metrics["upload_requests"] += 1
        elif endpoint == "/api/question":
            self.metrics["question_requests"] += 1
        
        if not success:
            self.metrics["error_count"] += 1
        
        # 记录响应时间
        self.response_times.append(response_time)
        if len(self.response_times) > 1000:  # 保持最近1000次记录
            self.response_times = self.response_times[-1000:]
        
        # 更新平均响应时间
        if self.response_times:
            self.metrics["avg_response_time"] = sum(self.response_times) / len(self.response_times)
    
    def update_job_metrics(self, job_status_counts: Dict[str, int]):
        """更新任务状态指标"""
        self.metrics["active_jobs"] = job_status_counts.get("processing", 0) + job_status_counts.get("pending", 0)
        self.metrics["completed_jobs"] = job_status_counts.get("completed", 0)
        self.metrics["failed_jobs"] = job_status_counts.get("failed", 0)
    
    def get_metrics(self) -> Dict:
        """获取当前指标"""
        return self.metrics.copy()
    
    def reset_metrics(self):
        """重置指标"""
        self.metrics = {key: 0 if isinstance(value, (int, float)) else value 
                       for key, value in self.metrics.items()}
        self.response_times = []


class ConfigValidator:
    """配置验证器"""
    
    REQUIRED_ENV_VARS = [
        "DATA_DIR",
        "OUTPUT_DIR"
    ]
    
    OPTIONAL_ENV_VARS = {
        "OPENAI_API_KEY": "",
        "OLLAMA_BASE_URL": "http://localhost:11434",
        "MAX_UPLOAD_SIZE": "500",  # MB
        "MAX_CONCURRENT_JOBS": "5"
    }
    
    @classmethod
    def validate_environment(cls) -> Tuple[bool, List[str]]:
        """验证环境变量配置"""
        missing_vars = []
        warnings = []
        
        # 检查必需的环境变量
        for var in cls.REQUIRED_ENV_VARS:
            if not os.getenv(var):
                missing_vars.append(var)
        
        # 检查可选的环境变量
        for var, default in cls.OPTIONAL_ENV_VARS.items():
            if not os.getenv(var):
                warnings.append(f"{var} 未设置，使用默认值: {default}")
        
        if warnings:
            for warning in warnings:
                logger.warning(warning)
        
        return len(missing_vars) == 0, missing_vars
    
    @classmethod
    def validate_directories(cls, config) -> Tuple[bool, List[str]]:
        """验证目录配置"""
        errors = []
        
        try:
            # 检查数据目录
            data_dir = Path(config.DATA_DIR)
            if not data_dir.exists():
                data_dir.mkdir(parents=True, exist_ok=True)
            
            # 检查输出目录
            output_dir = Path(config.OUTPUT_DIR)
            if not output_dir.exists():
                output_dir.mkdir(parents=True, exist_ok=True)
            
            # 检查写入权限
            test_file = data_dir / "test_write.tmp"
            try:
                test_file.write_text("test")
                test_file.unlink()
            except Exception as e:
                errors.append(f"数据目录无写入权限: {e}")
            
        except Exception as e:
            errors.append(f"目录验证失败: {e}")
        
        return len(errors) == 0, errors


# 创建全局实例
def create_file_manager(config):
    """创建文件管理器实例"""
    return FileManager(config.DATA_DIR)


def create_api_metrics():
    """创建API指标收集器实例"""
    return APIMetrics()


# 中间件函数
import time
from datetime import datetime

async def add_process_time_header(request, call_next):
    """添加处理时间头部的中间件"""
    start_time = time.time()
    response = await call_next(request)
    process_time = time.time() - start_time
    response.headers["X-Process-Time"] = str(process_time)
    return response


def setup_logging(log_level: str = "INFO"):
    """设置日志配置"""
    import logging.config
    
    config = {
        'version': 1,
        'disable_existing_loggers': False,
        'formatters': {
            'default': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            },
            'detailed': {
                'format': '%(asctime)s - %(name)s - %(levelname)s - %(module)s - %(funcName)s - %(message)s',
            },
        },
        'handlers': {
            'console': {
                'class': 'logging.StreamHandler',
                'level': log_level,
                'formatter': 'default',
                'stream': 'ext://sys.stdout',
            },
            'file': {
                'class': 'logging.FileHandler',
                'level': 'INFO',
                'formatter': 'detailed',
                'filename': 'api.log',
                'mode': 'a',
            },
        },
        'loggers': {
            '': {
                'level': log_level,
                'handlers': ['console', 'file'],
            },
        },
    }
    
    logging.config.dictConfig(config)