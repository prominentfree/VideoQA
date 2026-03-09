"""
智能问答系统主管道
整合LLM客户端、prompt工程、对话管理和质量评估
"""
import asyncio
import time
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass, asdict
import logging

from .client_manager import LLMClientManager, LLMRequest, LLMResponse
from .prompt_engine import PromptEngine, ContextInfo
from .conversation_manager import ConversationManager
from .quality_assessor import QualityAssessor, EvaluationContext, QualityMetrics
from src.retrieval import VideoRetrievalPipeline, RetrievalQuery
from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class QARequest:
    """问答请求数据结构"""
    question: str
    user_id: str = "default"
    session_id: Optional[str] = None
    retrieval_k: int = 5
    preferred_model: str = "Qwen/Qwen2.5-72B-Instruct"
    include_sources: bool = True
    max_response_length: int = 1000


@dataclass
class QAResponse:
    """问答响应数据结构"""
    answer: str
    question_type: str
    confidence_score: float
    response_time: float
    sources: List[Dict] = None
    quality_metrics: Optional[QualityMetrics] = None
    session_id: Optional[str] = None
    cached: bool = False
    model_used: str = ""


class VideoQAPipeline:
    """视频问答系统"""
    
    def __init__(self, retrieval_index_name: str = "default"):
        # 初始化各个组件
        self.llm_manager = LLMClientManager()
        self.prompt_engine = PromptEngine()
        self.conversation_manager = ConversationManager()
        self.quality_assessor = QualityAssessor()
        
        # 初始化检索系统
        self.retrieval_pipeline = VideoRetrievalPipeline(
            index_name=retrieval_index_name
        )
        self._load_retrieval_index()
        
        # 性能统计
        self.performance_stats = {
            "total_queries": 0,
            "avg_response_time": 0.0,
            "avg_confidence": 0.0,
            "cache_hit_rate": 0.0
        }
        
        logger.info("视频问答系统初始化完成")
    
    def _load_retrieval_index(self):
        """加载检索索引"""
        try:
            success = self.retrieval_pipeline.load_existing_index()
            if success:
                logger.info("检索索引加载成功")
            else:
                logger.warning("检索索引加载失败，请先构建索引")
        except Exception as e:
            logger.error(f"检索索引加载异常: {e}")
    
    async def process_question(self, request: QARequest) -> QAResponse:
        """处理问答请求"""
        start_time = time.time()
        
        try:
            # 1. 检索相关内容
            retrieval_results = await self._retrieve_relevant_content(
                request.question, request.retrieval_k
            )
            
            # 2. 获取对话上下文
            conversation_context = self._get_conversation_context(
                request.session_id, request.question
            )
            
            # 3. 生成prompt
            context_info = ContextInfo(
                video_segments=retrieval_results,
                conversation_history=conversation_context
            )
            
            prompt_data = self.prompt_engine.generate_prompt(
                request.question, context_info
            )
            
            # 4. 调用LLM生成回答
            llm_request = LLMRequest(
                messages=prompt_data["messages"],
                model=request.preferred_model,
                max_tokens=request.max_response_length,
                temperature=0.7,
                user_id=request.user_id
            )
            
            llm_response = await self.llm_manager.generate_response(llm_request)
            
            # 5. 评估回答质量
            quality_metrics = self._assess_answer_quality(
                request.question,
                llm_response.content,
                retrieval_results,
                prompt_data["question_type"]
            )
            
            # 6. 更新对话历史
            if request.session_id:
                self._update_conversation_history(
                    request.session_id,
                    request.question,
                    llm_response.content,
                    prompt_data["question_type"],
                    {"retrieval_results": len(retrieval_results)},
                    llm_response.response_time,
                    quality_metrics.overall_score
                )
            
            # 7. 构建响应
            response_time = time.time() - start_time
            
            response = QAResponse(
                answer=llm_response.content,
                question_type=prompt_data["question_type"],
                confidence_score=quality_metrics.overall_score,
                response_time=response_time,
                sources=retrieval_results if request.include_sources else None,
                quality_metrics=quality_metrics,
                session_id=request.session_id,
                cached=llm_response.cached,
                model_used=llm_response.model
            )
            
            # 8. 更新性能统计
            self._update_performance_stats(response)
            
            logger.info(f"问答处理完成: {response_time:.2f}s, "
                       f"置信度: {quality_metrics.overall_score:.3f}")
            
            return response
            
        except Exception as e:
            logger.error(f"问答处理失败: {e}")
            
            # 返回错误响应
            error_response = QAResponse(
                answer="抱歉，处理您的问题时出现了错误。请稍后重试。",
                question_type="error",
                confidence_score=0.0,
                response_time=time.time() - start_time,
                model_used="error"
            )
            
            return error_response
    
    async def _retrieve_relevant_content(self, question: str, k: int) -> List[Dict]:
        """检索相关内容"""
        try:
            retrieval_query = RetrievalQuery(text=question, k=k)
            retrieval_result = self.retrieval_pipeline.search(
                retrieval_query, strategy="hybrid"
            )
            
            # 转换为统一格式
            formatted_results = []
            for result in retrieval_result.results:
                formatted_result = {
                    "text": result["text"],
                    "similarity_score": result.get("hybrid_score", 
                                                 result.get("similarity_score", 0)),
                    "metadata": result.get("metadata", {}),
                    "start_time": result.get("metadata", {}).get("start_time", 0),
                    "end_time": result.get("metadata", {}).get("end_time", 0)
                }
                formatted_results.append(formatted_result)
            
            return formatted_results
            
        except Exception as e:
            logger.error(f"内容检索失败: {e}")
            return []
    
    def _get_conversation_context(self, session_id: Optional[str], 
                                 current_question: str) -> List[Dict[str, str]]:
        """获取对话上下文"""
        if not session_id:
            return []
        
        try:
            return self.conversation_manager.get_conversation_context(
                session_id, current_question
            )
        except Exception as e:
            logger.error(f"获取对话上下文失败: {e}")
            return []
    
    def _assess_answer_quality(self, question: str, answer: str,
                              sources: List[Dict], question_type: str) -> QualityMetrics:
        """评估回答质量"""
        try:
            evaluation_context = EvaluationContext(
                question=question,
                answer=answer,
                source_context=sources,
                question_type=question_type
            )
            
            return self.quality_assessor.assess_quality(evaluation_context)
            
        except Exception as e:
            logger.error(f"质量评估失败: {e}")
            # 返回默认质量指标
            return QualityMetrics(overall_score=0.5)
    
    def _update_conversation_history(self, session_id: str, question: str,
                                   answer: str, question_type: str,
                                   context_used: Dict, response_time: float,
                                   confidence_score: float):
        """更新对话历史"""
        try:
            self.conversation_manager.add_turn(
                session_id=session_id,
                user_input=question,
                assistant_response=answer,
                question_type=question_type,
                context_used=context_used,
                response_time=response_time,
                confidence_score=confidence_score
            )
        except Exception as e:
            logger.error(f"更新对话历史失败: {e}")
    
    def _update_performance_stats(self, response: QAResponse):
        """更新性能统计"""
        self.performance_stats["total_queries"] += 1
        
        # 更新平均响应时间
        total = self.performance_stats["total_queries"]
        old_avg_time = self.performance_stats["avg_response_time"]
        self.performance_stats["avg_response_time"] = (
            (old_avg_time * (total - 1) + response.response_time) / total
        )
        
        # 更新平均置信度
        old_avg_conf = self.performance_stats["avg_confidence"]
        self.performance_stats["avg_confidence"] = (
            (old_avg_conf * (total - 1) + response.confidence_score) / total
        )
        
        # 更新缓存命中率
        if response.cached:
            cache_hits = self.performance_stats.get("cache_hits", 0) + 1
            self.performance_stats["cache_hits"] = cache_hits
            self.performance_stats["cache_hit_rate"] = cache_hits / total
    
    async def batch_process_questions(self, requests: List[QARequest]) -> List[QAResponse]:
        """批量处理问答请求"""
        logger.info(f"开始批量处理 {len(requests)} 个问题")
        
        # 并发处理
        tasks = [self.process_question(request) for request in requests]
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常
        valid_responses = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                logger.error(f"批量处理第 {i} 个问题失败: {response}")
                error_response = QAResponse(
                    answer="批量处理时出现错误",
                    question_type="error",
                    confidence_score=0.0,
                    response_time=0.0
                )
                valid_responses.append(error_response)
            else:
                valid_responses.append(response)
        
        return valid_responses
    
    def start_conversation(self, user_id: str, 
                          initial_context: Dict[str, Any] = None) -> str:
        """开始新的对话会话"""
        session_id = self.conversation_manager.start_session(
            user_id, initial_context
        )
        logger.info(f"启动新对话会话: {session_id}")
        return session_id
    
    def end_conversation(self, session_id: str):
        """结束对话会话"""
        self.conversation_manager.end_session(session_id)
        logger.info(f"结束对话会话: {session_id}")
    
    def get_conversation_analysis(self, session_id: str) -> Dict[str, Any]:
        """获取对话分析"""
        return self.conversation_manager.get_session_analysis(session_id)
    
    def get_system_status(self) -> Dict[str, Any]:
        """获取系统状态"""
        llm_stats = self.llm_manager.get_client_stats()
        retrieval_stats = self.retrieval_pipeline.get_system_stats()
        
        return {
            "performance": self.performance_stats,
            "llm_clients": llm_stats,
            "retrieval_system": asdict(retrieval_stats),
            "active_conversations": len(self.conversation_manager.active_sessions)
        }
    
    async def improve_answer_with_feedback(self, session_id: str, turn_id: str,
                                         feedback: str, user_question: str) -> Optional[QAResponse]:
        """基于用户反馈改进答案"""
        # 记录反馈
        self.conversation_manager.add_user_feedback(session_id, turn_id, feedback)
        
        # 如果反馈是负面的，尝试重新生成答案
        if any(word in feedback.lower() for word in ["不对", "错误", "不满意", "重新"]):
            logger.info(f"基于负面反馈重新生成答案: {feedback}")
            
            # 创建改进的请求
            improved_request = QARequest(
                question=f"请重新回答这个问题，注意用户的反馈：{feedback}。原问题：{user_question}",
                session_id=session_id,
                preferred_model="gpt-4" if "gpt-4" in self.llm_manager.get_available_clients() else "gpt-3.5-turbo"
            )
            
            return await self.process_question(improved_request)
        
        return None


class AdvancedFeatures:
    """高级功能扩展"""
    
    def __init__(self, qa_pipeline: VideoQAPipeline):
        self.qa_pipeline = qa_pipeline
    
    async def multi_turn_reasoning(self, questions: List[str], 
                                 user_id: str) -> List[QAResponse]:
        """多轮推理问答"""
        session_id = self.qa_pipeline.start_conversation(user_id)
        responses = []
        
        for question in questions:
            request = QARequest(
                question=question,
                user_id=user_id,
                session_id=session_id
            )
            
            response = await self.qa_pipeline.process_question(request)
            responses.append(response)
        
        return responses
    
    async def comparative_analysis(self, topic1: str, topic2: str, 
                                 user_id: str) -> QAResponse:
        """比较分析"""
        question = f"请比较和分析{topic1}与{topic2}的异同点、优缺点和应用场景。"
        
        request = QARequest(
            question=question,
            user_id=user_id,
            retrieval_k=8,  # 获取更多上下文
            max_response_length=1500  # 允许更长的回答
        )
        
        return await self.qa_pipeline.process_question(request)
    
    async def summarize_video_content(self, video_topic: str, 
                                    user_id: str) -> QAResponse:
        """视频内容总结"""
        question = f"请总结关于{video_topic}的视频主要内容，包括核心观点、关键信息和重要结论。"
        
        request = QARequest(
            question=question,
            user_id=user_id,
            retrieval_k=10,  # 获取更全面的内容
            max_response_length=2000
        )
        
        return await self.qa_pipeline.process_question(request)


async def main():
    """测试函数"""
    # 初始化问答系统
    qa_pipeline = VideoQAPipeline("test_index")
    
    # 测试单个问题
    request = QARequest(
        question="什么是深度学习？",
        user_id="test_user",
        retrieval_k=3
    )
    
    response = await qa_pipeline.process_question(request)
    
    print("问答结果:")
    print(f"问题: {request.question}")
    print(f"回答: {response.answer}")
    print(f"问题类型: {response.question_type}")
    print(f"置信度: {response.confidence_score:.3f}")
    print(f"响应时间: {response.response_time:.2f}s")
    print(f"使用模型: {response.model_used}")
    print(f"缓存命中: {response.cached}")
    
    if response.sources:
        print(f"参考来源: {len(response.sources)}个")
        for i, source in enumerate(response.sources[:2]):
            print(f"  来源{i+1}: {source['text'][:50]}...")
    
    # 测试对话
    session_id = qa_pipeline.start_conversation("test_user")
    
    conversation_questions = [
        "什么是机器学习？",
        "它与人工智能有什么关系？",
        "请举个具体的应用例子"
    ]
    
    for question in conversation_questions:
        conv_request = QARequest(
            question=question,
            user_id="test_user",
            session_id=session_id
        )
        
        conv_response = await qa_pipeline.process_question(conv_request)
        print(f"\n对话 - {question}")
        print(f"回答: {conv_response.answer[:100]}...")
    
    # 分析对话质量
    analysis = qa_pipeline.get_conversation_analysis(session_id)
    print(f"\n对话质量分析: {analysis}")
    
    # 系统状态
    status = qa_pipeline.get_system_status()
    print(f"\n系统状态: {status['performance']}")


if __name__ == "__main__":
    asyncio.run(main())