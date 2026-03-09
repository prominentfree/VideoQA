"""
智能检索器模块
实现混合检索算法，结合语义相似度和时间权重
"""
import numpy as np
import time
from typing import List, Dict, Optional, Tuple, Union
import logging
from dataclasses import dataclass
from abc import ABC, abstractmethod

from .embeddings import EmbeddingManager
from .vector_store import MultiLevelVectorStore, SearchResult
from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class RetrievalQuery:
    """检索查询数据结构"""
    text: str
    query_type: str = "general"  # general, specific, temporal
    time_context: Optional[Dict] = None
    filters: Optional[Dict] = None
    k: int = 10


@dataclass
class RetrievalResult:
    """检索结果数据结构"""
    query: str
    results: List[Dict]
    retrieval_time: float
    total_candidates: int
    reranked: bool = False
    strategy_used: str = ""


class RetrievalStrategy(ABC):
    """检索策略抽象基类"""
    
    @abstractmethod
    def retrieve(self, query: RetrievalQuery, vector_store: MultiLevelVectorStore, 
                embedding_manager: EmbeddingManager) -> RetrievalResult:
        pass


class SemanticRetrievalStrategy(RetrievalStrategy):
    """纯语义检索策略"""
    
    def retrieve(self, query: RetrievalQuery, vector_store: MultiLevelVectorStore, 
                embedding_manager: EmbeddingManager) -> RetrievalResult:
        start_time = time.time()
        
        # 生成查询向量
        query_vector = embedding_manager.encode_texts([query.text])[0]
        
        # 多级检索
        search_results = vector_store.search_both_levels(query_vector, query.k * 2)
        
        # 合并结果
        all_results = []
        total_candidates = 0
        
        for level, result in search_results.items():
            total_candidates += result.total_results
            for i, (idx, dist, text, meta) in enumerate(
                zip(result.indices, result.distances, result.texts, result.metadata)
            ):
                all_results.append({
                    'index': idx,
                    'distance': dist,
                    'similarity_score': 1.0 / (1.0 + dist),  # 转换为相似度
                    'text': text,
                    'metadata': meta,
                    'level': level,
                    'rank': i + 1
                })
        
        # 按相似度排序
        all_results.sort(key=lambda x: x['similarity_score'], reverse=True)
        final_results = all_results[:query.k]
        
        retrieval_time = time.time() - start_time
        
        return RetrievalResult(
            query=query.text,
            results=final_results,
            retrieval_time=retrieval_time,
            total_candidates=total_candidates,
            strategy_used="semantic"
        )


class TemporalAwareRetrievalStrategy(RetrievalStrategy):
    """时间感知检索策略"""
    
    def __init__(self, temporal_weight: float = 0.3):
        self.temporal_weight = temporal_weight
    
    def _calculate_temporal_score(self, result_metadata: Dict, 
                                 query_time_context: Dict) -> float:
        """计算时间相关性分数"""
        if not query_time_context or 'start_time' not in result_metadata:
            return 0.5  # 默认中性分数
        
        result_time = result_metadata.get('start_time', 0)
        query_start = query_time_context.get('preferred_start_time')
        query_end = query_time_context.get('preferred_end_time')
        
        if query_start is not None and query_end is not None:
            # 查询有时间范围偏好
            if query_start <= result_time <= query_end:
                return 1.0  # 完全匹配
            else:
                # 计算距离最近边界的时间差
                min_distance = min(abs(result_time - query_start), 
                                 abs(result_time - query_end))
                # 使用指数衰减
                return np.exp(-min_distance / 60.0)  # 60秒为衰减单位
        
        return 0.5
    
    def retrieve(self, query: RetrievalQuery, vector_store: MultiLevelVectorStore, 
                embedding_manager: EmbeddingManager) -> RetrievalResult:
        start_time = time.time()
        
        # 首先进行语义检索
        semantic_strategy = SemanticRetrievalStrategy()
        semantic_result = semantic_strategy.retrieve(query, vector_store, embedding_manager)
        
        # 如果没有时间上下文，直接返回语义结果
        if not query.time_context:
            semantic_result.strategy_used = "temporal_aware_fallback"
            return semantic_result
        
        # 重新计算分数，结合时间权重
        for result in semantic_result.results:
            semantic_score = result['similarity_score']
            temporal_score = self._calculate_temporal_score(
                result['metadata'], query.time_context
            )
            
            # 混合分数
            combined_score = (1 - self.temporal_weight) * semantic_score + \
                           self.temporal_weight * temporal_score
            
            result['temporal_score'] = temporal_score
            result['combined_score'] = combined_score
            result['original_semantic_score'] = semantic_score
        
        # 按混合分数重新排序
        semantic_result.results.sort(key=lambda x: x['combined_score'], reverse=True)
        semantic_result.reranked = True
        semantic_result.strategy_used = "temporal_aware"
        semantic_result.retrieval_time = time.time() - start_time
        
        return semantic_result


class HybridRetrievalStrategy(RetrievalStrategy):
    """混合检索策略，结合多种信号"""
    
    def __init__(self, semantic_weight: float = 0.6, temporal_weight: float = 0.2, 
                 diversity_weight: float = 0.2):
        self.semantic_weight = semantic_weight
        self.temporal_weight = temporal_weight
        self.diversity_weight = diversity_weight
        
        # 确保权重和为1
        total_weight = semantic_weight + temporal_weight + diversity_weight
        self.semantic_weight /= total_weight
        self.temporal_weight /= total_weight
        self.diversity_weight /= total_weight
    
    def _calculate_diversity_score(self, result: Dict, existing_results: List[Dict]) -> float:
        """计算多样性分数，避免结果过于相似"""
        if not existing_results:
            return 1.0
        
        # 计算与已选结果的最大相似度
        max_similarity = 0.0
        current_text = result['text']
        
        for existing in existing_results:
            # 简单的文本相似度计算（可以用更复杂的方法）
            existing_text = existing['text']
            common_words = set(current_text.split()) & set(existing_text.split())
            similarity = len(common_words) / max(len(current_text.split()), 
                                               len(existing_text.split()))
            max_similarity = max(max_similarity, similarity)
        
        # 多样性分数与相似度成反比
        return 1.0 - max_similarity
    
    def retrieve(self, query: RetrievalQuery, vector_store: MultiLevelVectorStore, 
                embedding_manager: EmbeddingManager) -> RetrievalResult:
        start_time = time.time()
        
        # 首先获取更多候选结果
        query_extended = RetrievalQuery(
            text=query.text,
            query_type=query.query_type,
            time_context=query.time_context,
            filters=query.filters,
            k=query.k * 3  # 获取3倍的候选结果
        )
        
        # 使用时间感知策略获取初始结果
        temporal_strategy = TemporalAwareRetrievalStrategy(self.temporal_weight)
        initial_result = temporal_strategy.retrieve(query_extended, vector_store, embedding_manager)
        
        # 重新评分，加入多样性
        final_results = []
        candidates = initial_result.results
        
        for i, candidate in enumerate(candidates):
            semantic_score = candidate.get('original_semantic_score', candidate['similarity_score'])
            temporal_score = candidate.get('temporal_score', 0.5)
            diversity_score = self._calculate_diversity_score(candidate, final_results)
            
            # 混合评分
            hybrid_score = (self.semantic_weight * semantic_score + 
                          self.temporal_weight * temporal_score + 
                          self.diversity_weight * diversity_score)
            
            candidate['diversity_score'] = diversity_score
            candidate['hybrid_score'] = hybrid_score
            
            # 使用贪心算法选择，保证多样性
            if len(final_results) < query.k:
                final_results.append(candidate)
                # 重新排序以保持质量
                final_results.sort(key=lambda x: x['hybrid_score'], reverse=True)
        
        retrieval_time = time.time() - start_time
        
        return RetrievalResult(
            query=query.text,
            results=final_results,
            retrieval_time=retrieval_time,
            total_candidates=initial_result.total_candidates,
            reranked=True,
            strategy_used="hybrid"
        )


class IntelligentRetriever:
    """智能检索器主类"""
    
    def __init__(self, embedding_manager: EmbeddingManager = None, 
                 vector_store: MultiLevelVectorStore = None):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        self.vector_store = vector_store
        
        # 检索策略
        self.strategies = {
            'semantic': SemanticRetrievalStrategy(),
            'temporal': TemporalAwareRetrievalStrategy(),
            'hybrid': HybridRetrievalStrategy()
        }
        
        # 性能统计
        self.query_history = []
        
    def set_vector_store(self, vector_store: MultiLevelVectorStore):
        """设置向量存储"""
        self.vector_store = vector_store
    
    def retrieve(self, query: Union[str, RetrievalQuery], 
                strategy: str = "hybrid") -> RetrievalResult:
        """执行检索"""
        if self.vector_store is None:
            raise ValueError("向量存储未设置，请先调用set_vector_store")
        
        # 规范化查询
        if isinstance(query, str):
            query = RetrievalQuery(text=query)
        
        # 选择策略
        if strategy not in self.strategies:
            logger.warning(f"未知策略 {strategy}，使用默认hybrid策略")
            strategy = "hybrid"
        
        strategy_impl = self.strategies[strategy]
        
        # 执行检索
        logger.info(f"执行检索: '{query.text[:50]}...', 策略: {strategy}")
        result = strategy_impl.retrieve(query, self.vector_store, self.embedding_manager)
        
        # 记录性能
        self.query_history.append({
            'query': query.text,
            'strategy': strategy,
            'retrieval_time': result.retrieval_time,
            'total_results': result.total_candidates,
            'timestamp': time.time()
        })
        
        # 检查性能指标
        if result.retrieval_time > 0.1:  # 目标<100ms
            logger.warning(f"检索时间超标: {result.retrieval_time:.3f}s > 0.1s")
        
        logger.info(f"检索完成: {len(result.results)}个结果, 耗时: {result.retrieval_time:.3f}s")
        
        return result
    
    def batch_retrieve(self, queries: List[Union[str, RetrievalQuery]], 
                      strategy: str = "hybrid") -> List[RetrievalResult]:
        """批量检索"""
        results = []
        
        start_time = time.time()
        for i, query in enumerate(queries):
            result = self.retrieve(query, strategy)
            results.append(result)
            
            if (i + 1) % 10 == 0:
                logger.info(f"批量检索进度: {i + 1}/{len(queries)}")
        
        total_time = time.time() - start_time
        avg_time = total_time / len(queries)
        
        logger.info(f"批量检索完成: {len(queries)}个查询, 平均耗时: {avg_time:.3f}s")
        
        return results
    
    def get_performance_stats(self) -> Dict:
        """获取性能统计"""
        if not self.query_history:
            return {}
        
        retrieval_times = [q['retrieval_time'] for q in self.query_history]
        
        return {
            'total_queries': len(self.query_history),
            'avg_retrieval_time': np.mean(retrieval_times),
            'median_retrieval_time': np.median(retrieval_times),
            'max_retrieval_time': np.max(retrieval_times),
            'queries_under_100ms': sum(1 for t in retrieval_times if t < 0.1),
            'performance_ratio': sum(1 for t in retrieval_times if t < 0.1) / len(retrieval_times)
        }
    
    def explain_retrieval(self, result: RetrievalResult) -> Dict:
        """解释检索结果"""
        explanation = {
            'query': result.query,
            'strategy_used': result.strategy_used,
            'total_candidates': result.total_candidates,
            'final_results': len(result.results),
            'retrieval_time': result.retrieval_time,
            'reranked': result.reranked
        }
        
        if result.results:
            # 分析结果分布
            scores = []
            levels = []
            
            for res in result.results:
                if 'hybrid_score' in res:
                    scores.append(res['hybrid_score'])
                elif 'combined_score' in res:
                    scores.append(res['combined_score'])
                else:
                    scores.append(res['similarity_score'])
                
                levels.append(res.get('level', 'unknown'))
            
            explanation.update({
                'score_range': [min(scores), max(scores)],
                'avg_score': np.mean(scores),
                'level_distribution': {level: levels.count(level) for level in set(levels)}
            })
        
        return explanation


def main():
    """测试函数"""
    from .embeddings import EmbeddingManager
    from .vector_store import MultiLevelVectorStore
    
    # 创建测试数据
    embedding_manager = EmbeddingManager()
    test_text = """
    这是第一个测试段落，讲述了人工智能的基础知识。
    人工智能包括机器学习、深度学习等多个领域。
    第二个段落讨论了计算机视觉的应用。
    计算机视觉在自动驾驶、医疗诊断等领域有重要作用。
    第三个段落介绍了自然语言处理技术。
    自然语言处理帮助计算机理解和生成人类语言。
    """
    
    # 创建向量存储
    hierarchical_embeddings = embedding_manager.create_hierarchical_embeddings(test_text)
    vector_store = MultiLevelVectorStore()
    vector_store.build_from_hierarchical_embeddings(hierarchical_embeddings)
    
    # 创建检索器
    retriever = IntelligentRetriever(embedding_manager, vector_store)
    
    # 测试不同策略
    test_queries = [
        "人工智能的应用",
        "机器学习技术",
        "计算机视觉应用"
    ]
    
    for strategy in ['semantic', 'temporal', 'hybrid']:
        print(f"\n测试策略: {strategy}")
        for query in test_queries:
            result = retriever.retrieve(query, strategy)
            print(f"查询: {query}")
            print(f"结果数量: {len(result.results)}, 耗时: {result.retrieval_time:.3f}s")
            
            if result.results:
                top_result = result.results[0]
                print(f"最佳匹配: {top_result['text'][:50]}...")
    
    # 性能统计
    stats = retriever.get_performance_stats()
    print(f"\n性能统计: {stats}")


if __name__ == "__main__":
    main()