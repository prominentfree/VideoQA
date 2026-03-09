"""
提供RESTful API接口用于视频处理和智能问答
"""
import asyncio
import os
import shutil
import tempfile
import uuid
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any
import logging

from fastapi import FastAPI, HTTPException, UploadFile, File, Form, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel, Field
import uvicorn

# 添加项目路径
import sys
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.preprocessing import VideoPreprocessingPipeline
from src.retrieval import VideoRetrievalPipeline
from src.llm import VideoQAPipeline, QARequest, QAResponse
from config import get_config

config = get_config()

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建FastAPI应用
app = FastAPI(
    title="VideoQA Intelligence System API",
    description="基于多模态融合的视频知识问答系统",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# 配置CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 挂载静态文件
static_dir = Path(__file__).parent.parent.parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")

# 全局状态
processing_jobs: Dict[str, Dict] = {}  # 处理任务状态
qa_pipeline: Optional[VideoQAPipeline] = None
preprocessing_pipeline: Optional[VideoPreprocessingPipeline] = None
retrieval_pipeline: Optional[VideoRetrievalPipeline] = None

# 数据模型定义
class VideoUploadResponse(BaseModel):
    job_id: str
    message: str
    status: str
    upload_time: str

class ProcessingStatus(BaseModel):
    job_id: str
    status: str  # pending, processing, completed, failed
    progress: float
    message: str
    start_time: Optional[str] = None
    end_time: Optional[str] = None
    result: Optional[Dict] = None
    error: Optional[str] = None

class QuestionRequest(BaseModel):
    question: str
    session_id: Optional[str] = None
    user_id: str = "api_user"
    retrieval_k: int = Field(default=5, ge=1, le=20)
    model: str = "gpt-3.5-turbo"
    include_sources: bool = True

class QuestionResponse(BaseModel):
    answer: str
    question_type: str
    confidence_score: float
    response_time: float
    sources: Optional[List[Dict]] = None
    session_id: Optional[str] = None
    cached: bool = False
    model_used: str

class SessionRequest(BaseModel):
    user_id: str = "user"
    context: Optional[Dict] = None

class SessionResponse(BaseModel):
    session_id: str
    message: str
    user_id: str

class IndexBuildRequest(BaseModel):
    index_name: str = "default"
    description: Optional[str] = None

class IndexBuildResponse(BaseModel):
    success: bool
    index_name: str
    total_documents: int
    build_time: float
    message: str

class SystemStatus(BaseModel):
    status: str
    uptime: float
    total_jobs: int
    active_sessions: int
    performance_stats: Dict
    service_health: Dict

# 启动时初始化
@app.on_event("startup")
async def startup_event():
    global qa_pipeline, preprocessing_pipeline, retrieval_pipeline
    
    logger.info("初始化VideoQA系统组件...")
    
    try:
        # 初始化处理管道
        preprocessing_pipeline = VideoPreprocessingPipeline()
        retrieval_pipeline = VideoRetrievalPipeline()
        qa_pipeline = VideoQAPipeline()
        
        # 尝试加载现有索引
        if retrieval_pipeline.load_existing_index():
            logger.info("检索索引加载成功")
        else:
            logger.warning("检索索引未找到，部分功能可能受限")
        
        logger.info("VideoQA系统初始化完成")
        
    except Exception as e:
        logger.error(f"系统初始化失败: {e}")


# # 根路径 - 返回简单的HTML页面
# @app.get("/", response_class=HTMLResponse)
# async def root():
#     """返回系统主页"""
#     html_content = """
#     <!DOCTYPE html>
#     <html>
#     <head>
#         <title>VideoQA Intelligence System</title>
#         <meta charset="utf-8">
#         <style>
#             body { font-family: Arial, sans-serif; max-width: 800px; margin: 50px auto; padding: 20px; }
#             .header { text-align: center; color: #333; }
#             .feature { margin: 20px 0; padding: 15px; background: #f5f5f5; border-radius: 5px; }
#             .api-link { display: inline-block; margin: 10px; padding: 8px 16px; background: #007bff; color: white; text-decoration: none; border-radius: 4px; }
#             .status { color: #28a745; }
#         </style>
#     </head>
#     <body>
#         <div class="header">
#             <h1>VideoQA Intelligence System</h1>
#             <p>基于多模态融合的视频知识问答系统</p>
#             <p class="status">✅ 系统运行正常</p>
#         </div>
        
#         <div class="feature">
#             <h3>视频处理</h3>
#             <p>智能场景分段、音频转录、关键帧提取</p>
#         </div>
        
#         <div class="feature">
#             <h3>智能检索</h3>
#             <p>基于语义相似度的高性能向量检索</p>
#         </div>
        
#         <div class="feature">
#             <h3>智能问答</h3>
#             <p>多轮对话、动态prompt、质量评估</p>
#         </div>
        
#         <div style="text-align: center; margin-top: 30px;">
#             <a href="/docs" class="api-link">API文档</a>
#             <a href="/redoc" class="api-link">ReDoc</a>
#             <a href="/status" class="api-link">系统状态</a>
#         </div>
#     </body>
#     </html>
#     """
#     return html_content

# 视频上传端点
@app.post("/api/upload", response_model=VideoUploadResponse)
async def upload_video(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    description: Optional[str] = Form(None)
):

    # 验证文件类型
    if not file.filename.lower().endswith(('.mp4', '.mkv', '.webm')):
        raise HTTPException(status_code=400, detail="不支持的视频格式")
    # 创建任务ID
    job_id = str(uuid.uuid4())
    
    # 保存上传的文件
    upload_dir = Path(config.DATA_DIR) / "uploads"
    upload_dir.mkdir(exist_ok=True)
    
    file_path = upload_dir / f"{job_id}_{file.filename}"
    
    try:
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")
    
    # 初始化任务状态
    processing_jobs[job_id] = {
        "status": "pending",
        "progress": 0.0,
        "message": "视频上传完成，等待处理",
        "start_time": datetime.now().isoformat(),
        "file_path": str(file_path),
        "filename": file.filename,
        "description": description,
        "result": None,
        "error": None
    }
    
    # 后台处理视频
    background_tasks.add_task(process_video_background, job_id, str(file_path))
    
    return VideoUploadResponse(
        job_id=job_id,
        message="视频上传成功，开始处理",
        status="pending",
        upload_time=datetime.now().isoformat()
    )

async def process_video_background(job_id: str, file_path: str):
    try:
        # 更新状态为处理中
        processing_jobs[job_id]["status"] = "processing"
        processing_jobs[job_id]["message"] = "正在处理视频..."
        processing_jobs[job_id]["progress"] = 0.1
        # 执行视频处理
        result = preprocessing_pipeline.process_video(file_path)
        
        if result.status == "success":
            processing_jobs[job_id]["status"] = "completed"
            processing_jobs[job_id]["message"] = "视频处理完成"
            processing_jobs[job_id]["progress"] = 1.0
            processing_jobs[job_id]["end_time"] = datetime.now().isoformat()
            processing_jobs[job_id]["result"] = {
                "video_duration": result.video_duration,
                "processing_time": result.processing_time,
                "segments_count": len(result.segments),
                "keyframes_count": len(result.keyframes),
                "transcript_language": result.transcript_language,
                "transcript_length": len(result.full_transcript),
                "output_files": {
                    "metadata": str(result.output_dir / "metadata"),
                    "frames": str(result.output_dir / "frames"),
                    "transcripts": str(result.output_dir / "transcripts")
                }
            }
        else:
            processing_jobs[job_id]["status"] = "failed"
            processing_jobs[job_id]["message"] = f"处理失败: {result.status}"
            processing_jobs[job_id]["error"] = result.status
            processing_jobs[job_id]["end_time"] = datetime.now().isoformat()
            
    except Exception as e:
        processing_jobs[job_id]["status"] = "failed"
        processing_jobs[job_id]["message"] = f"处理异常: {str(e)}"
        processing_jobs[job_id]["error"] = str(e)
        processing_jobs[job_id]["end_time"] = datetime.now().isoformat()
        logger.error(f"视频处理失败 {job_id}: {e}")


# 查询处理状态
@app.get("/api/job/{job_id}", response_model=ProcessingStatus)
async def get_job_status(job_id: str):
    """查询视频处理任务状态"""
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="任务ID不存在")
    
    job_data = processing_jobs[job_id]
    return ProcessingStatus(
        job_id=job_id,
        status=job_data["status"],
        progress=job_data["progress"],
        message=job_data["message"],
        start_time=job_data.get("start_time"),
        end_time=job_data.get("end_time"),
        result=job_data.get("result"),
        error=job_data.get("error")
    )


# 获取所有任务状态
@app.get("/api/jobs", response_model=List[ProcessingStatus])
async def get_all_jobs():
    """获取所有处理任务的状态"""
    jobs = []
    for job_id, job_data in processing_jobs.items():
        jobs.append(ProcessingStatus(
            job_id=job_id,
            status=job_data["status"],
            progress=job_data["progress"],
            message=job_data["message"],
            start_time=job_data.get("start_time"),
            end_time=job_data.get("end_time"),
            result=job_data.get("result"),
            error=job_data.get("error")
        ))
    return jobs


# 构建检索索引
@app.post("/api/index/build", response_model=IndexBuildResponse)
async def build_index(request: IndexBuildRequest):
    """构建或重建检索索引"""
    try:
        # 查找已处理的视频数据
        metadata_dir = Path(config.OUTPUT_DIR) / "metadata"
        
        if not metadata_dir.exists():
            raise HTTPException(status_code=400, detail="未找到已处理的视频数据")
        
        # 加载预处理结果
        preprocessing_results = []
        for result_file in metadata_dir.glob("*_multimodal_result.json"):
            try:
                import json
                with open(result_file, 'r', encoding='utf-8') as f:
                    result = json.load(f)
                    preprocessing_results.append(result)
            except Exception as e:
                logger.warning(f"加载结果文件失败: {result_file}, 错误: {e}")
        
        if not preprocessing_results:
            raise HTTPException(status_code=400, detail="未找到有效的预处理结果")
        
        # 构建索引
        retrieval_pipeline_new = VideoRetrievalPipeline(index_name=request.index_name)
        build_result = retrieval_pipeline_new.build_index_from_preprocessing_results(preprocessing_results)
        
        if build_result.success:
            # 更新全局检索管道
            global retrieval_pipeline
            retrieval_pipeline = retrieval_pipeline_new
            
            return IndexBuildResponse(
                success=True,
                index_name=request.index_name,
                total_documents=build_result.total_documents,
                build_time=build_result.build_time,
                message=f"索引构建成功，包含{build_result.total_documents}个文档"
            )
        else:
            raise HTTPException(status_code=500, detail=f"索引构建失败: {build_result.error_message}")
            
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"索引构建异常: {e}")
        raise HTTPException(status_code=500, detail=f"索引构建异常: {str(e)}")


# 创建对话会话
@app.post("/api/session", response_model=SessionResponse)
async def create_session(request: SessionRequest):
    """创建新的对话会话"""
    try:
        session_id = qa_pipeline.start_conversation(request.user_id, request.context)
        
        return SessionResponse(
            session_id=session_id,
            message="对话会话创建成功",
            user_id=request.user_id
        )
    except Exception as e:
        logger.error(f"创建会话失败: {e}")
        raise HTTPException(status_code=500, detail=f"创建会话失败: {str(e)}")


# 智能问答
@app.post("/api/question", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """处理用户问题并返回智能回答"""
    try:
        # 创建内部请求对象
        qa_request = QARequest(
            question=request.question,
            user_id=request.user_id,
            session_id=request.session_id,
            retrieval_k=request.retrieval_k,
            preferred_model=request.model,
            include_sources=request.include_sources
        )
        
        # 处理问题
        response = await qa_pipeline.process_question(qa_request)
        
        return QuestionResponse(
            answer=response.answer,
            question_type=response.question_type,
            confidence_score=response.confidence_score,
            response_time=response.response_time,
            sources=response.sources,
            session_id=response.session_id,
            cached=response.cached,
            model_used=response.model_used
        )
        
    except Exception as e:
        logger.error(f"问答处理失败: {e}")
        raise HTTPException(status_code=500, detail=f"问答处理失败: {str(e)}")


# 系统状态
@app.get("/api/status", response_model=SystemStatus)
async def get_system_status():
    try:
        # 获取QA系统状态
        qa_status = qa_pipeline.get_system_status() if qa_pipeline else {}
        
        # 计算运行时间
        import time
        uptime = time.time() - startup_time if 'startup_time' in globals() else 0
        
        # 服务健康检查
        service_health = {
            "preprocessing": preprocessing_pipeline is not None,
            "retrieval": retrieval_pipeline is not None,
            "qa_pipeline": qa_pipeline is not None,
            "index_loaded": retrieval_pipeline.load_existing_index() if retrieval_pipeline else False
        }
        
        return SystemStatus(
            status="running",
            uptime=uptime,
            total_jobs=len(processing_jobs),
            active_sessions=qa_status.get("active_conversations", 0),
            performance_stats=qa_status.get("performance", {}),
            service_health=service_health
        )
        
    except Exception as e:
        logger.error(f"获取系统状态失败: {e}")
        raise HTTPException(status_code=500, detail=f"获取系统状态失败: {str(e)}")

@app.get("/health")
async def health_check():
    """简单的健康检查端点"""
    return {"status": "healthy", "timestamp": datetime.now().isoformat()}

@app.get("/api/job/{job_id}/download")
async def download_result(job_id: str):
    """下载视频处理结果文件"""
    if job_id not in processing_jobs:
        raise HTTPException(status_code=404, detail="任务ID不存在")
    
    job_data = processing_jobs[job_id]
    if job_data["status"] != "completed":
        raise HTTPException(status_code=400, detail="任务尚未完成")
    
    if job_data.get("result"):
        return job_data["result"]
    else:
        raise HTTPException(status_code=404, detail="结果文件不存在")

startup_time = None

@app.on_event("startup")
async def record_startup_time():
    global startup_time
    import time
    startup_time = time.time()

def create_app():
    """创建FastAPI应用实例"""
    return app

if __name__ == "__main__":
    # 开发模式运行
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )
    