"""
检索质量评估模块
实现Recall@K, MRR, NDCG等评估指标
"""
import numpy as np
from typing import List, Dict, Set, Tuple, Optional
import logging
from dataclasses import dataclass
import json
import time
from pathlib import Path

from .retriever import IntelligentRetriever, RetrievalResult, RetrievalQuery
from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EvaluationResult:
    """评估结果数据结构"""
    metric_name: str
    score: float
    query_count: int
    evaluation_time: float
    details: Optional[Dict] = None


@dataclass
class GroundTruth:
    """真值数据结构"""
    query: str
    relevant_docs: Set[int]  # 相关文档的索引集合
    highly_relevant_docs: Set[int] = None  # 高度相关文档（用于分级评估）


class RetrievalEvaluator:
    """检索质量评估器"""
    
    def __init__(self):
        self.evaluation_history = []
    
    def calculate_recall_at_k(self, retrieved_indices: List[int], 
                             relevant_indices: Set[int], k: int) -> float:
        """计算Recall@K"""
        if not relevant_indices:
            return 0.0
        
        retrieved_k = set(retrieved_indices[:k])
        relevant_retrieved = retrieved_k.intersection(relevant_indices)
        
        return len(relevant_retrieved) / len(relevant_indices)
    
    def calculate_precision_at_k(self, retrieved_indices: List[int], 
                               relevant_indices: Set[int], k: int) -> float:
        """计算Precision@K"""
        if k == 0:
            return 0.0
        
        retrieved_k = set(retrieved_indices[:k])
        relevant_retrieved = retrieved_k.intersection(relevant_indices)
        
        return len(relevant_retrieved) / k
    
    def calculate_mrr(self, retrieved_indices: List[int], 
                     relevant_indices: Set[int]) -> float:
        """计算Mean Reciprocal Rank (MRR)"""
        for i, doc_id in enumerate(retrieved_indices):
            if doc_id in relevant_indices:
                return 1.0 / (i + 1)
        return 0.0
    
    def calculate_ndcg_at_k(self, retrieved_indices: List[int], 
                           relevant_indices: Set[int], 
                           highly_relevant_indices: Set[int] = None, k: int = 10) -> float:
        """计算Normalized Discounted Cumulative Gain (NDCG@K)"""
        if not relevant_indices:
            return 0.0
        
        # 计算DCG
        dcg = 0.0
        for i, doc_id in enumerate(retrieved_indices[:k]):
            if doc_id in relevant_indices:
                relevance = 2 if (highly_relevant_indices and doc_id in highly_relevant_indices) else 1
                dcg += relevance / np.log2(i + 2)  # i+2 因为log2(1)=0
        
        # 计算IDCG（理想DCG）
        ideal_relevances = []
        if highly_relevant_indices:
            ideal_relevances.extend([2] * len(highly_relevant_indices))
        ideal_relevances.extend([1] * (len(relevant_indices) - len(highly_relevant_indices or set())))
        
        idcg = 0.0
        for i, relevance in enumerate(ideal_relevances[:k]):
            idcg += relevance / np.log2(i + 2)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def calculate_map(self, retrieved_indices: List[int], 
                     relevant_indices: Set[int]) -> float:
        """计算Mean Average Precision (MAP)"""
        if not relevant_indices:
            return 0.0
        
        precision_sum = 0.0
        relevant_count = 0
        
        for i, doc_id in enumerate(retrieved_indices):
            if doc_id in relevant_indices:
                relevant_count += 1
                precision_at_i = relevant_count / (i + 1)
                precision_sum += precision_at_i
        
        return precision_sum / len(relevant_indices) if len(relevant_indices) > 0 else 0.0
    
    def evaluate_single_query(self, retrieval_result: RetrievalResult, 
                             ground_truth: GroundTruth, k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, float]:
        """评估单个查询的检索结果"""
        retrieved_indices = [res['index'] for res in retrieval_result.results]
        relevant_indices = ground_truth.relevant_docs
        highly_relevant_indices = ground_truth.highly_relevant_docs or set()
        
        metrics = {}
        
        # 计算各种指标
        for k in k_values:
            metrics[f'recall@{k}'] = self.calculate_recall_at_k(retrieved_indices, relevant_indices, k)
            metrics[f'precision@{k}'] = self.calculate_precision_at_k(retrieved_indices, relevant_indices, k)
            metrics[f'ndcg@{k}'] = self.calculate_ndcg_at_k(
                retrieved_indices, relevant_indices, highly_relevant_indices, k
            )
        
        # MRR和MAP
        metrics['mrr'] = self.calculate_mrr(retrieved_indices, relevant_indices)
        metrics['map'] = self.calculate_map(retrieved_indices, relevant_indices)
        
        return metrics
    
    def evaluate_retriever(self, retriever: IntelligentRetriever, 
                          test_queries: List[GroundTruth], 
                          strategy: str = "hybrid", k_values: List[int] = [1, 3, 5, 10]) -> Dict[str, EvaluationResult]:
        """评估检索器在测试集上的性能"""
        start_time = time.time()
        
        all_metrics = {f'recall@{k}': [] for k in k_values}
        all_metrics.update({f'precision@{k}': [] for k in k_values})
        all_metrics.update({f'ndcg@{k}': [] for k in k_values})
        all_metrics.update({'mrr': [], 'map': []})
        
        logger.info(f"开始评估 {len(test_queries)} 个查询")
        
        for i, ground_truth in enumerate(test_queries):
            # 执行检索
            query = RetrievalQuery(text=ground_truth.query, k=max(k_values))
            retrieval_result = retriever.retrieve(query, strategy)
            
            # 计算指标
            query_metrics = self.evaluate_single_query(retrieval_result, ground_truth, k_values)
            
            # 累积指标
            for metric, value in query_metrics.items():
                if metric in all_metrics:
                    all_metrics[metric].append(value)
            
            if (i + 1) % 10 == 0:
                logger.info(f"评估进度: {i + 1}/{len(test_queries)}")
        
        # 计算平均指标
        evaluation_time = time.time() - start_time
        results = {}
        
        for metric, values in all_metrics.items():
            if values:
                avg_score = np.mean(values)
                results[metric] = EvaluationResult(
                    metric_name=metric,
                    score=avg_score,
                    query_count=len(values),
                    evaluation_time=evaluation_time / len(all_metrics),
                    details={
                        'std': np.std(values),
                        'min': np.min(values),
                        'max': np.max(values),
                        'median': np.median(values)
                    }
                )
        
        logger.info(f"评估完成，耗时: {evaluation_time:.2f}s")
        
        # 记录评估历史
        self.evaluation_history.append({
            'timestamp': time.time(),
            'strategy': strategy,
            'query_count': len(test_queries),
            'results': {k: v.score for k, v in results.items()},
            'evaluation_time': evaluation_time
        })
        
        return results
    
    def compare_strategies(self, retriever: IntelligentRetriever, 
                          test_queries: List[GroundTruth], 
                          strategies: List[str] = ['semantic', 'temporal', 'hybrid']) -> Dict[str, Dict]:
        """比较不同检索策略的性能"""
        comparison_results = {}
        
        for strategy in strategies:
            logger.info(f"评估策略: {strategy}")
            results = self.evaluate_retriever(retriever, test_queries, strategy)
            comparison_results[strategy] = results
        
        return comparison_results
    
    def analyze_retrieval_quality(self, retrieval_result: RetrievalResult, 
                                 ground_truth: GroundTruth) -> Dict:
        """深入分析单个检索结果的质量"""
        retrieved_indices = [res['index'] for res in retrieval_result.results]
        relevant_indices = ground_truth.relevant_docs
        
        analysis = {
            'query': retrieval_result.query,
            'total_retrieved': len(retrieved_indices),
            'total_relevant': len(relevant_indices),
            'strategy_used': retrieval_result.strategy_used,
            'retrieval_time': retrieval_result.retrieval_time
        }
        
        # 分析检索到的相关文档
        relevant_retrieved = []
        irrelevant_retrieved = []
        
        for i, (result, idx) in enumerate(zip(retrieval_result.results, retrieved_indices)):
            if idx in relevant_indices:
                relevant_retrieved.append({
                    'rank': i + 1,
                    'index': idx,
                    'score': result.get('hybrid_score', result.get('similarity_score', 0)),
                    'text_preview': result['text'][:100]
                })
            else:
                irrelevant_retrieved.append({
                    'rank': i + 1,
                    'index': idx,
                    'score': result.get('hybrid_score', result.get('similarity_score', 0)),
                    'text_preview': result['text'][:100]
                })
        
        analysis['relevant_retrieved'] = relevant_retrieved
        analysis['irrelevant_retrieved'] = irrelevant_retrieved
        
        # 分析遗漏的相关文档
        retrieved_set = set(retrieved_indices)
        missed_relevant = relevant_indices - retrieved_set
        analysis['missed_relevant_count'] = len(missed_relevant)
        
        return analysis
    
    def generate_evaluation_report(self, evaluation_results: Dict[str, EvaluationResult], 
                                 output_path: str = None) -> str:
        """生成评估报告"""
        report_lines = []
        report_lines.append("检索质量评估报告")
        report_lines.append("=" * 50)
        report_lines.append(f"评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")
        report_lines.append(f"查询数量: {list(evaluation_results.values())[0].query_count}")
        report_lines.append("")
        
        # 主要指标
        report_lines.append("主要性能指标:")
        report_lines.append("-" * 30)
        
        key_metrics = ['recall@1', 'recall@5', 'recall@10', 'mrr', 'map', 'ndcg@10']
        for metric in key_metrics:
            if metric in evaluation_results:
                result = evaluation_results[metric]
                report_lines.append(f"{metric:12}: {result.score:.4f} (±{result.details['std']:.4f})")
        
        report_lines.append("")
        
        # 详细指标
        report_lines.append("详细指标:")
        report_lines.append("-" * 30)
        
        for metric, result in evaluation_results.items():
            report_lines.append(f"{metric}:")
            report_lines.append(f"  平均值: {result.score:.4f}")
            report_lines.append(f"  标准差: {result.details['std']:.4f}")
            report_lines.append(f"  最小值: {result.details['min']:.4f}")
            report_lines.append(f"  最大值: {result.details['max']:.4f}")
            report_lines.append(f"  中位数: {result.details['median']:.4f}")
            report_lines.append("")
        
        # 性能分析
        report_lines.append("性能分析:")
        report_lines.append("-" * 30)
        
        recall_10 = evaluation_results.get('recall@10')
        mrr = evaluation_results.get('mrr')
        
        if recall_10:
            if recall_10.score >= 0.8:
                report_lines.append("✓ Recall@10表现优秀 (>= 0.8)")
            elif recall_10.score >= 0.6:
                report_lines.append("○ Recall@10表现良好 (>= 0.6)")
            else:
                report_lines.append("✗ Recall@10需要改进 (< 0.6)")
        
        if mrr:
            if mrr.score >= 0.7:
                report_lines.append("✓ MRR表现优秀 (>= 0.7)")
            elif mrr.score >= 0.5:
                report_lines.append("○ MRR表现良好 (>= 0.5)")
            else:
                report_lines.append("✗ MRR需要改进 (< 0.5)")
        
        report_content = "\n".join(report_lines)
        
        # 保存报告
        if output_path:
            with open(output_path, 'w', encoding='utf-8') as f:
                f.write(report_content)
            logger.info(f"评估报告已保存: {output_path}")
        
        return report_content


class TestDataGenerator:
    """测试数据生成器，用于创建评估数据集"""
    
    def __init__(self):
        pass
    
    def create_synthetic_ground_truth(self, video_metadata: List[Dict], 
                                    query_templates: List[str]) -> List[GroundTruth]:
        """基于视频元数据创建合成的真值数据"""
        ground_truths = []
        
        for template in query_templates:
            for i, metadata in enumerate(video_metadata):
                # 根据模板生成查询
                if "transcript_text" in metadata:
                    text = metadata["transcript_text"]
                    words = text.split()
                    
                    if len(words) > 5:
                        # 从文本中提取关键词生成查询
                        key_words = words[:3]  # 前3个词作为查询
                        query = " ".join(key_words)
                        
                        # 当前段以及相邻段作为相关文档
                        relevant_docs = {i}
                        if i > 0:
                            relevant_docs.add(i - 1)
                        if i < len(video_metadata) - 1:
                            relevant_docs.add(i + 1)
                        
                        ground_truths.append(GroundTruth(
                            query=query,
                            relevant_docs=relevant_docs,
                            highly_relevant_docs={i}
                        ))
        
        return ground_truths[:50]  # 限制数量
    
    def save_ground_truth(self, ground_truths: List[GroundTruth], save_path: str):
        """保存真值数据"""
        data = []
        for gt in ground_truths:
            data.append({
                'query': gt.query,
                'relevant_docs': list(gt.relevant_docs),
                'highly_relevant_docs': list(gt.highly_relevant_docs) if gt.highly_relevant_docs else []
            })
        
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"真值数据已保存: {save_path}")
    
    def load_ground_truth(self, load_path: str) -> List[GroundTruth]:
        """加载真值数据"""
        with open(load_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        ground_truths = []
        for item in data:
            ground_truths.append(GroundTruth(
                query=item['query'],
                relevant_docs=set(item['relevant_docs']),
                highly_relevant_docs=set(item.get('highly_relevant_docs', []))
            ))
        
        return ground_truths


def main():
    """测试函数"""
    # 这里只是演示评估器的基本功能
    evaluator = RetrievalEvaluator()
    
    # 创建模拟数据
    retrieved_indices = [1, 3, 5, 7, 9]
    relevant_indices = {1, 3, 8, 9}
    
    # 测试各种指标
    recall_5 = evaluator.calculate_recall_at_k(retrieved_indices, relevant_indices, 5)
    precision_5 = evaluator.calculate_precision_at_k(retrieved_indices, relevant_indices, 5)
    mrr = evaluator.calculate_mrr(retrieved_indices, relevant_indices)
    ndcg_5 = evaluator.calculate_ndcg_at_k(retrieved_indices, relevant_indices, k=5)
    
    print("评估指标测试:")
    print(f"Recall@5: {recall_5:.4f}")
    print(f"Precision@5: {precision_5:.4f}")
    print(f"MRR: {mrr:.4f}")
    print(f"NDCG@5: {ndcg_5:.4f}")


if __name__ == "__main__":
    main()