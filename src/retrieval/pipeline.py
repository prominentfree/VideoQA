"""
检索系统主管道
整合多模态嵌入、向量存储和智能检索功能
"""
import json
import time
from pathlib import Path
from typing import List, Dict, Optional, Union
import logging
from dataclasses import dataclass, asdict

from .embeddings import EmbeddingManager, BatchEmbeddingProcessor
from .vector_store import MultiLevelVectorStore
from .retriever import IntelligentRetriever, RetrievalQuery, RetrievalResult
from .evaluator import RetrievalEvaluator, TestDataGenerator
from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class IndexBuildResult:
    """索引构建结果"""
    success: bool
    total_documents: int
    sentence_count: int
    chunk_count: int
    build_time: float
    index_size_mb: float
    error_message: str = ""


@dataclass
class RetrievalSystemStats:
    """检索系统统计信息"""
    total_documents: int
    total_queries: int
    avg_retrieval_time: float
    avg_recall_at_10: float
    index_build_time: float
    last_updated: float


class VideoRetrievalPipeline:
    """视频检索系统主管道"""
    
    def __init__(self, embedding_model: str = None, index_name: str = "default"):
        self.embedding_model = embedding_model or "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
        self.index_name = index_name
        
        # 核心组件
        self.embedding_manager = EmbeddingManager(self.embedding_model)
        self.batch_processor = BatchEmbeddingProcessor(self.embedding_manager)
        self.vector_store = MultiLevelVectorStore()
        self.retriever = IntelligentRetriever(self.embedding_manager, self.vector_store)
        self.evaluator = RetrievalEvaluator()
        
        # 状态跟踪
        self.is_index_built = False
        self.build_stats = None
        
        logger.info(f"初始化视频检索管道: 模型={self.embedding_model}, 索引={index_name}")
    
    def build_index_from_preprocessing_results(self, preprocessing_results: List[Dict]) -> IndexBuildResult:
        """从预处理结果构建索引"""
        start_time = time.time()
        
        try:
            logger.info(f"开始构建索引，输入 {len(preprocessing_results)} 个视频的处理结果")
            
            # 提取所有视频的文本数据
            all_video_data = []
            total_segments = 0
            
            for result in preprocessing_results:
                if result.get('status') == 'success' and result.get('aligned_segments'):
                    all_video_data.append(result)
                    total_segments += len(result['aligned_segments'])
            
            if not all_video_data:
                return IndexBuildResult(
                    success=False,
                    total_documents=0,
                    sentence_count=0,
                    chunk_count=0,
                    build_time=0,
                    index_size_mb=0,
                    error_message="没有有效的预处理结果"
                )
            
            logger.info(f"有效视频数据: {len(all_video_data)}, 总片段数: {total_segments}")
            
            # 批量处理嵌入
            hierarchical_embeddings = self.batch_processor.process_video_transcripts(all_video_data)
            
            if not hierarchical_embeddings:
                return IndexBuildResult(
                    success=False,
                    total_documents=0,
                    sentence_count=0,
                    chunk_count=0,
                    build_time=0,
                    index_size_mb=0,
                    error_message="嵌入生成失败"
                )
            
            # 构建向量存储
            success = self.vector_store.build_from_hierarchical_embeddings(
                hierarchical_embeddings, all_video_data
            )
            
            if not success:
                return IndexBuildResult(
                    success=False,
                    total_documents=len(all_video_data),
                    sentence_count=0,
                    chunk_count=0,
                    build_time=time.time() - start_time,
                    index_size_mb=0,
                    error_message="向量存储构建失败"
                )
            
            # 更新检索器
            self.retriever.set_vector_store(self.vector_store)
            self.is_index_built = True
            
            build_time = time.time() - start_time
            
            # 计算统计信息
            sentence_count = len(hierarchical_embeddings['sentence_level'].texts) if 'sentence_level' in hierarchical_embeddings else 0
            chunk_count = len(hierarchical_embeddings['chunk_level'].texts) if 'chunk_level' in hierarchical_embeddings else 0
            
            # 估算索引大小
            sentence_stats = self.vector_store.sentence_store.get_stats()
            chunk_stats = self.vector_store.chunk_store.get_stats()
            total_size_mb = sentence_stats.memory_usage_mb + chunk_stats.memory_usage_mb
            
            # 保存索引
            save_success = self.vector_store.save_all(self.index_name)
            if save_success:
                logger.info(f"索引已保存: {self.index_name}")
            
            result = IndexBuildResult(
                success=True,
                total_documents=len(all_video_data),
                sentence_count=sentence_count,
                chunk_count=chunk_count,
                build_time=build_time,
                index_size_mb=total_size_mb
            )
            
            self.build_stats = result
            
            logger.info(f"索引构建完成: {sentence_count}个句子, {chunk_count}个块, 耗时: {build_time:.2f}s")
            
            return result
            
        except Exception as e:
            logger.error(f"索引构建失败: {e}")
            return IndexBuildResult(
                success=False,
                total_documents=0,
                sentence_count=0,
                chunk_count=0,
                build_time=time.time() - start_time,
                index_size_mb=0,
                error_message=str(e)
            )
    
    def load_existing_index(self, index_name: str = None) -> bool:
        """加载现有索引"""
        index_name = index_name or self.index_name
        
        try:
            success = self.vector_store.load_all(index_name)
            
            if success:
                self.retriever.set_vector_store(self.vector_store)
                self.is_index_built = True
                logger.info(f"索引加载成功: {index_name}")
            else:
                logger.error(f"索引加载失败: {index_name}")
            
            return success
            
        except Exception as e:
            logger.error(f"索引加载异常: {e}")
            return False
    
    def search(self, query: Union[str, RetrievalQuery], 
              strategy: str = "hybrid", k: int = 10) -> RetrievalResult:
        """执行检索"""
        if not self.is_index_built:
            raise ValueError("索引未构建或加载，请先调用build_index或load_existing_index")
        
        # 规范化查询
        if isinstance(query, str):
            query = RetrievalQuery(text=query, k=k)
        
        return self.retriever.retrieve(query, strategy)
    
    def batch_search(self, queries: List[Union[str, RetrievalQuery]], 
                    strategy: str = "hybrid") -> List[RetrievalResult]:
        """批量检索"""
        if not self.is_index_built:
            raise ValueError("索引未构建或加载")
        
        return self.retriever.batch_retrieve(queries, strategy)
    
    def add_new_videos(self, new_preprocessing_results: List[Dict]) -> bool:
        """增量添加新视频到现有索引"""
        if not self.is_index_built:
            logger.error("索引未构建，无法增量添加")
            return False
        
        try:
            logger.info(f"增量添加 {len(new_preprocessing_results)} 个新视频")
            
            # 处理新视频的嵌入
            new_hierarchical_embeddings = self.batch_processor.process_video_transcripts(
                new_preprocessing_results
            )
            
            if not new_hierarchical_embeddings:
                logger.error("新视频嵌入生成失败")
                return False
            
            # 增量添加到向量存储
            success = True
            
            if 'sentence_level' in new_hierarchical_embeddings:
                sentence_result = new_hierarchical_embeddings['sentence_level']
                sentence_metadata = self.vector_store._create_sentence_metadata(
                    sentence_result, new_preprocessing_results
                )
                
                if not self.vector_store.sentence_store.add_vectors(sentence_result, sentence_metadata):
                    success = False
            
            if 'chunk_level' in new_hierarchical_embeddings:
                chunk_result = new_hierarchical_embeddings['chunk_level']
                chunk_metadata = self.vector_store._create_chunk_metadata(
                    chunk_result, new_preprocessing_results
                )
                
                if not self.vector_store.chunk_store.add_vectors(chunk_result, chunk_metadata):
                    success = False
            
            if success:
                # 保存更新后的索引
                self.vector_store.save_all(self.index_name)
                logger.info("增量添加完成，索引已更新")
            
            return success
            
        except Exception as e:
            logger.error(f"增量添加失败: {e}")
            return False
    
    def evaluate_performance(self, test_queries: List[str] = None, 
                           create_synthetic_test: bool = True) -> Dict:
        """评估检索性能"""
        if not self.is_index_built:
            raise ValueError("索引未构建，无法评估")
        
        # 创建测试数据
        if test_queries is None and create_synthetic_test:
            # 从索引中提取一些文本作为测试查询
            test_queries = self._create_synthetic_test_queries()
        
        if not test_queries:
            logger.warning("没有测试查询，无法评估")
            return {}
        
        logger.info(f"开始性能评估，{len(test_queries)} 个测试查询")
        
        # 执行检索测试
        retrieval_times = []
        recall_scores = []
        
        for query in test_queries:
            start_time = time.time()
            result = self.search(query, k=10)
            retrieval_time = time.time() - start_time
            
            retrieval_times.append(retrieval_time)
            
            # 简单的相关性评估（基于文本重叠）
            if result.results:
                # 计算查询词在结果中的出现率作为简单的recall指标
                query_words = set(query.lower().split())
                relevant_count = 0
                
                for res in result.results:
                    result_words = set(res['text'].lower().split())
                    overlap = len(query_words.intersection(result_words))
                    if overlap > 0:
                        relevant_count += 1
                
                recall = relevant_count / len(result.results)
                recall_scores.append(recall)
        
        # 计算性能统计
        performance_stats = {
            'total_test_queries': len(test_queries),
            'avg_retrieval_time': sum(retrieval_times) / len(retrieval_times),
            'max_retrieval_time': max(retrieval_times),
            'queries_under_100ms': sum(1 for t in retrieval_times if t < 0.1),
            'performance_target_met': sum(1 for t in retrieval_times if t < 0.1) / len(retrieval_times) > 0.8,
            'avg_recall_estimate': sum(recall_scores) / len(recall_scores) if recall_scores else 0,
            'retrieval_system_stats': self.get_system_stats()
        }
        
        logger.info(f"性能评估完成:")
        logger.info(f"平均检索时间: {performance_stats['avg_retrieval_time']:.3f}s")
        logger.info(f"<100ms查询比例: {performance_stats['queries_under_100ms']}/{len(test_queries)}")
        logger.info(f"性能目标达成: {performance_stats['performance_target_met']}")
        
        return performance_stats
    
    def _create_synthetic_test_queries(self, count: int = 20) -> List[str]:
        """创建合成测试查询"""
        test_queries = []
        
        # 从句子级存储中提取一些文本片段作为查询
        if hasattr(self.vector_store.sentence_store, 'texts') and self.vector_store.sentence_store.texts:
            texts = self.vector_store.sentence_store.texts
            
            # 每隔几个文本选择一个，并截取部分作为查询
            step = max(1, len(texts) // count)
            for i in range(0, min(len(texts), count * step), step):
                text = texts[i]
                words = text.split()
                if len(words) > 3:
                    # 取前几个词作为查询
                    query = " ".join(words[:min(5, len(words))])
                    test_queries.append(query)
        
        return test_queries[:count]
    
    def get_system_stats(self) -> RetrievalSystemStats:
        """获取系统统计信息"""
        if not self.is_index_built:
            return RetrievalSystemStats(0, 0, 0, 0, 0, 0)
        
        sentence_stats = self.vector_store.sentence_store.get_stats()
        chunk_stats = self.vector_store.chunk_store.get_stats()
        retriever_stats = self.retriever.get_performance_stats()
        
        return RetrievalSystemStats(
            total_documents=sentence_stats.total_vectors + chunk_stats.total_vectors,
            total_queries=retriever_stats.get('total_queries', 0),
            avg_retrieval_time=retriever_stats.get('avg_retrieval_time', 0),
            avg_recall_at_10=0,  # 需要更复杂的评估才能得到
            index_build_time=self.build_stats.build_time if self.build_stats else 0,
            last_updated=time.time()
        )
    
    def save_pipeline_state(self, save_path: str):
        """保存管道状态"""
        state = {
            'embedding_model': self.embedding_model,
            'index_name': self.index_name,
            'is_index_built': self.is_index_built,
            'build_stats': asdict(self.build_stats) if self.build_stats else None,
            'system_stats': asdict(self.get_system_stats()),
            'save_timestamp': time.time()
        }
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        
        logger.info(f"管道状态已保存: {save_path}")


def main():
    """测试主函数"""
    # 演示管道的基本使用
    pipeline = VideoRetrievalPipeline(index_name="test_index")
    
    # 创建一些模拟的预处理结果
    mock_preprocessing_results = [
        {
            'video_path': 'test1.mp4',
            'status': 'success',
            'aligned_segments': [
                {
                    'segment_id': 0,
                    'start_time': 0.0,
                    'end_time': 5.0,
                    'transcript_text': '这是第一个测试视频片段，介绍了人工智能的基础知识。',
                    'transcript_confidence': 0.9
                },
                {
                    'segment_id': 1,
                    'start_time': 5.0,
                    'end_time': 10.0,
                    'transcript_text': '机器学习是人工智能的重要分支，包括监督学习和无监督学习。',
                    'transcript_confidence': 0.85
                }
            ]
        },
        {
            'video_path': 'test2.mp4',
            'status': 'success',
            'aligned_segments': [
                {
                    'segment_id': 0,
                    'start_time': 0.0,
                    'end_time': 8.0,
                    'transcript_text': '深度学习使用神经网络进行复杂的模式识别和预测。',
                    'transcript_confidence': 0.92
                }
            ]
        }
    ]
    
    # 构建索引
    print("构建索引...")
    build_result = pipeline.build_index_from_preprocessing_results(mock_preprocessing_results)
    
    if build_result.success:
        print(f"索引构建成功:")
        print(f"  文档数: {build_result.total_documents}")
        print(f"  句子数: {build_result.sentence_count}")
        print(f"  块数: {build_result.chunk_count}")
        print(f"  构建时间: {build_result.build_time:.2f}s")
        
        # 测试检索
        test_queries = ["人工智能", "机器学习", "深度学习"]
        
        for query in test_queries:
            print(f"\n搜索查询: '{query}'")
            result = pipeline.search(query, k=3)
            print(f"检索时间: {result.retrieval_time:.3f}s")
            print(f"结果数量: {len(result.results)}")
            
            for i, res in enumerate(result.results):
                print(f"  {i+1}. {res['text'][:50]}... (分数: {res.get('hybrid_score', res.get('similarity_score', 0)):.3f})")
        
        # 性能评估
        print("\n性能评估...")
        perf_stats = pipeline.evaluate_performance()
        print(f"平均检索时间: {perf_stats['avg_retrieval_time']:.3f}s")
        print(f"性能目标达成: {perf_stats['performance_target_met']}")
        
    else:
        print(f"索引构建失败: {build_result.error_message}")


if __name__ == "__main__":
    main()