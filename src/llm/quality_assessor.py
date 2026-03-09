"""
答案质量评估与反馈机制
实现多维度的答案质量评估和置信度计算
"""
import re
import math
import statistics
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from enum import Enum
import logging

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QualityDimension(Enum):
    """质量评估维度"""
    RELEVANCE = "relevance"          # 相关性
    ACCURACY = "accuracy"            # 准确性
    COMPLETENESS = "completeness"    # 完整性
    CLARITY = "clarity"              # 清晰度
    COHERENCE = "coherence"          # 连贯性
    EVIDENCE = "evidence"            # 证据支持


@dataclass
class QualityMetrics:
    """质量评估指标"""
    relevance_score: float = 0.0
    accuracy_score: float = 0.0
    completeness_score: float = 0.0
    clarity_score: float = 0.0
    coherence_score: float = 0.0
    evidence_score: float = 0.0
    overall_score: float = 0.0
    confidence_level: str = "low"
    issues: List[str] = None
    suggestions: List[str] = None


@dataclass
class EvaluationContext:
    """评估上下文"""
    question: str
    answer: str
    source_context: List[Dict] = None
    question_type: str = "general"
    expected_length: int = None
    reference_answers: List[str] = None


class RelevanceEvaluator:
    """相关性评估器"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words=None, max_features=1000)
    
    def evaluate_relevance(self, question: str, answer: str, 
                          context: List[Dict] = None) -> float:
        """评估答案与问题的相关性"""
        # 基于词汇重叠的相关性
        question_words = set(self._extract_keywords(question))
        answer_words = set(self._extract_keywords(answer))
        
        if not question_words:
            return 0.0
        
        overlap = len(question_words.intersection(answer_words))
        word_relevance = overlap / len(question_words)
        
        # 基于语义相似度的相关性
        semantic_relevance = self._compute_semantic_similarity(question, answer)
        
        # 基于上下文的相关性
        context_relevance = 0.0
        if context:
            context_text = " ".join([item.get('text', '') for item in context])
            context_relevance = self._compute_semantic_similarity(answer, context_text)
        
        # 综合计算
        relevance_score = (
            0.4 * word_relevance +
            0.4 * semantic_relevance +
            0.2 * context_relevance
        )
        
        return min(relevance_score, 1.0)
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        # 简单的关键词提取
        words = re.findall(r'\b\w+\b', text.lower())
        # 过滤停用词和短词
        stop_words = {'的', '了', '在', '是', '和', '与', '或', '但', '而', '因为', '所以',
                     'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
        keywords = [word for word in words if len(word) > 2 and word not in stop_words]
        return keywords
    
    def _compute_semantic_similarity(self, text1: str, text2: str) -> float:
        """计算语义相似度"""
        if not text1 or not text2:
            return 0.0
        
        try:
            # 使用TF-IDF向量化
            vectors = self.vectorizer.fit_transform([text1, text2])
            similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
            return max(0.0, similarity)
        except Exception:
            # 如果TF-IDF失败，使用简单的词汇重叠
            words1 = set(self._extract_keywords(text1))
            words2 = set(self._extract_keywords(text2))
            if not words1 or not words2:
                return 0.0
            intersection = len(words1.intersection(words2))
            union = len(words1.union(words2))
            return intersection / union if union > 0 else 0.0


class AccuracyEvaluator:
    """准确性评估器"""
    
    def evaluate_accuracy(self, answer: str, context: List[Dict] = None,
                         reference_answers: List[str] = None) -> float:
        """评估答案的准确性"""
        scores = []
        
        # 与参考答案的相似性
        if reference_answers:
            ref_similarity = self._compare_with_references(answer, reference_answers)
            scores.append(ref_similarity)
        
        # 与源上下文的一致性
        if context:
            context_consistency = self._check_context_consistency(answer, context)
            scores.append(context_consistency)
        
        # 事实性检查（基于规则）
        factual_score = self._check_factual_consistency(answer)
        scores.append(factual_score)
        
        # 矛盾检测
        contradiction_penalty = self._detect_contradictions(answer)
        
        # 综合计算
        if scores:
            base_score = statistics.mean(scores)
            accuracy_score = base_score * (1 - contradiction_penalty)
            return max(0.0, min(accuracy_score, 1.0))
        
        return 0.5  # 默认中等分数
    
    def _compare_with_references(self, answer: str, references: List[str]) -> float:
        """与参考答案比较"""
        if not references:
            return 0.5
        
        similarities = []
        for ref in references:
            # 简单的词汇重叠相似度
            answer_words = set(answer.lower().split())
            ref_words = set(ref.lower().split())
            
            if not answer_words or not ref_words:
                continue
            
            intersection = len(answer_words.intersection(ref_words))
            union = len(answer_words.union(ref_words))
            similarity = intersection / union if union > 0 else 0.0
            similarities.append(similarity)
        
        return max(similarities) if similarities else 0.0
    
    def _check_context_consistency(self, answer: str, context: List[Dict]) -> float:
        """检查与上下文的一致性"""
        context_text = " ".join([item.get('text', '') for item in context])
        
        # 检查答案中的关键信息是否出现在上下文中
        answer_facts = self._extract_factual_claims(answer)
        supported_facts = 0
        
        for fact in answer_facts:
            if fact.lower() in context_text.lower():
                supported_facts += 1
        
        if answer_facts:
            return supported_facts / len(answer_facts)
        
        return 0.8  # 如果没有明确的事实声明，给出高分
    
    def _extract_factual_claims(self, text: str) -> List[str]:
        """提取事实性声明"""
        # 简单的事实提取：寻找包含数字或专业术语的句子
        sentences = re.split(r'[。！？.!?]', text)
        factual_claims = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) < 10:
                continue
            
            # 包含数字的句子
            if re.search(r'\d+', sentence):
                factual_claims.append(sentence)
            # 包含专业术语的句子（简单判断）
            elif any(term in sentence for term in ['算法', '模型', '系统', '方法', '技术']):
                factual_claims.append(sentence)
        
        return factual_claims
    
    def _check_factual_consistency(self, answer: str) -> float:
        """检查事实一致性"""
        # 检查明显的逻辑错误
        if "不是" in answer and "是" in answer:
            # 简单的矛盾检测
            return 0.7
        
        # 检查数字的合理性
        numbers = re.findall(r'\d+', answer)
        if numbers:
            try:
                num_values = [int(n) for n in numbers]
                # 检查是否有不合理的大数字
                if any(n > 10000 for n in num_values):
                    return 0.8
            except ValueError:
                pass
        
        return 0.9  # 默认较高分数
    
    def _detect_contradictions(self, answer: str) -> float:
        """检测矛盾"""
        contradiction_patterns = [
            (r'不是.*但是.*是', 0.3),
            (r'不能.*却.*能', 0.3),
            (r'没有.*然而.*有', 0.2),
        ]
        
        penalty = 0.0
        for pattern, weight in contradiction_patterns:
            if re.search(pattern, answer, re.IGNORECASE):
                penalty += weight
        
        return min(penalty, 0.5)  # 最大惩罚50%


class CompletenessEvaluator:
    """完整性评估器"""
    
    def evaluate_completeness(self, question: str, answer: str,
                            question_type: str = "general") -> float:
        """评估答案的完整性"""
        # 基于问题类型的期望长度
        expected_aspects = self._get_expected_aspects(question, question_type)
        covered_aspects = self._identify_covered_aspects(answer, expected_aspects)
        
        # 长度评估
        length_score = self._evaluate_answer_length(answer, question_type)
        
        # 结构完整性
        structure_score = self._evaluate_answer_structure(answer, question_type)
        
        # 综合计算
        if expected_aspects:
            aspect_coverage = len(covered_aspects) / len(expected_aspects)
        else:
            aspect_coverage = 0.8  # 默认值
        
        completeness_score = (
            0.5 * aspect_coverage +
            0.3 * length_score +
            0.2 * structure_score
        )
        
        return min(completeness_score, 1.0)
    
    def _get_expected_aspects(self, question: str, question_type: str) -> List[str]:
        """获取期望的回答方面"""
        aspect_patterns = {
            "factual": ["定义", "特征", "用途"],
            "analytical": ["原因", "机制", "影响", "结论"],
            "comparative": ["相同点", "不同点", "优缺点"],
            "temporal": ["顺序", "过程", "发展"],
            "summarization": ["要点", "结论", "总体"]
        }
        
        return aspect_patterns.get(question_type, ["主要内容"])
    
    def _identify_covered_aspects(self, answer: str, expected_aspects: List[str]) -> List[str]:
        """识别已覆盖的方面"""
        covered = []
        answer_lower = answer.lower()
        
        aspect_keywords = {
            "定义": ["定义", "是指", "概念", "含义"],
            "特征": ["特征", "特点", "性质", "属性"],
            "用途": ["用于", "应用", "使用", "目的"],
            "原因": ["因为", "由于", "原因", "导致"],
            "机制": ["机制", "原理", "过程", "方式"],
            "影响": ["影响", "效果", "结果", "作用"],
            "结论": ["总之", "因此", "综上", "结论"],
            "相同点": ["相同", "共同", "都", "一样"],
            "不同点": ["不同", "差异", "区别", "而"],
            "优缺点": ["优点", "缺点", "优势", "劣势"],
            "顺序": ["首先", "然后", "接着", "最后"],
            "过程": ["过程", "步骤", "阶段", "流程"],
            "发展": ["发展", "演变", "变化", "进步"],
            "要点": ["要点", "关键", "重要", "主要"],
            "总体": ["整体", "总体", "全面", "综合"]
        }
        
        for aspect in expected_aspects:
            keywords = aspect_keywords.get(aspect, [aspect])
            if any(keyword in answer_lower for keyword in keywords):
                covered.append(aspect)
        
        return covered
    
    def _evaluate_answer_length(self, answer: str, question_type: str) -> float:
        """评估答案长度适当性"""
        char_count = len(answer)
        
        # 不同问题类型的期望长度范围
        length_ranges = {
            "factual": (50, 200),
            "analytical": (100, 400),
            "comparative": (150, 350),
            "temporal": (100, 300),
            "summarization": (80, 250),
            "general": (50, 250)
        }
        
        min_len, max_len = length_ranges.get(question_type, (50, 250))
        
        if char_count < min_len:
            return char_count / min_len
        elif char_count > max_len:
            return max(0.7, 1 - (char_count - max_len) / max_len)
        else:
            return 1.0
    
    def _evaluate_answer_structure(self, answer: str, question_type: str) -> float:
        """评估答案结构"""
        # 检查是否有适当的结构标识
        structure_indicators = [
            "首先", "其次", "最后", "总之",
            "一方面", "另一方面", "因此", "综上"
        ]
        
        indicator_count = sum(1 for indicator in structure_indicators 
                            if indicator in answer)
        
        # 检查句子数量
        sentence_count = len(re.split(r'[。！？.!?]', answer))
        
        # 结构分数
        structure_score = 0.0
        
        if sentence_count >= 3:  # 至少3个句子
            structure_score += 0.5
        
        if indicator_count > 0:  # 有结构指示词
            structure_score += 0.3
        
        if len(answer.split('\n')) > 1:  # 有段落分隔
            structure_score += 0.2
        
        return min(structure_score, 1.0)


class ClarityEvaluator:
    """清晰度评估器"""
    
    def evaluate_clarity(self, answer: str) -> float:
        """评估答案的清晰度"""
        # 词汇复杂度
        vocab_score = self._evaluate_vocabulary_complexity(answer)
        
        # 句子结构复杂度
        syntax_score = self._evaluate_syntax_complexity(answer)
        
        # 可读性评估
        readability_score = self._evaluate_readability(answer)
        
        # 术语使用适当性
        terminology_score = self._evaluate_terminology_usage(answer)
        
        clarity_score = (
            0.25 * vocab_score +
            0.25 * syntax_score +
            0.3 * readability_score +
            0.2 * terminology_score
        )
        
        return min(clarity_score, 1.0)
    
    def _evaluate_vocabulary_complexity(self, answer: str) -> float:
        """评估词汇复杂度"""
        words = answer.split()
        if not words:
            return 0.0
        
        # 计算平均词长
        avg_word_length = sum(len(word) for word in words) / len(words)
        
        # 适当的词长范围是3-6个字符
        if 3 <= avg_word_length <= 6:
            return 1.0
        elif avg_word_length < 3:
            return 0.7  # 太简单
        else:
            return max(0.5, 1.2 - avg_word_length / 10)  # 太复杂
    
    def _evaluate_syntax_complexity(self, answer: str) -> float:
        """评估句法复杂度"""
        sentences = re.split(r'[。！？.!?]', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if not sentences:
            return 0.0
        
        # 计算平均句长
        avg_sentence_length = sum(len(s) for s in sentences) / len(sentences)
        
        # 适当的句长范围是20-80个字符
        if 20 <= avg_sentence_length <= 80:
            return 1.0
        elif avg_sentence_length < 20:
            return 0.8  # 太短
        else:
            return max(0.6, 1.0 - (avg_sentence_length - 80) / 100)
    
    def _evaluate_readability(self, answer: str) -> float:
        """评估可读性"""
        # 简单的可读性评估
        score = 1.0
        
        # 检查是否有过多的专业术语
        technical_terms = len(re.findall(r'[\u4e00-\u9fff]{4,}', answer))  # 4字以上的中文词
        if technical_terms > len(answer) / 20:  # 超过5%
            score -= 0.2
        
        # 检查标点符号使用
        punctuation_ratio = len(re.findall(r'[，。！？；：]', answer)) / len(answer)
        if punctuation_ratio < 0.05:  # 标点太少
            score -= 0.1
        
        return max(score, 0.0)
    
    def _evaluate_terminology_usage(self, answer: str) -> float:
        """评估术语使用的适当性"""
        # 检查是否有适当的术语解释
        has_explanations = bool(re.search(r'(即|也就是说|指的是|意思是)', answer))
        
        if has_explanations:
            return 1.0
        else:
            return 0.8


class QualityAssessor:
    """答案质量评估器主类"""
    
    def __init__(self):
        self.relevance_evaluator = RelevanceEvaluator()
        self.accuracy_evaluator = AccuracyEvaluator()
        self.completeness_evaluator = CompletenessEvaluator()
        self.clarity_evaluator = ClarityEvaluator()
        
        # 评估权重
        self.weights = {
            QualityDimension.RELEVANCE: 0.25,
            QualityDimension.ACCURACY: 0.25,
            QualityDimension.COMPLETENESS: 0.2,
            QualityDimension.CLARITY: 0.15,
            QualityDimension.COHERENCE: 0.1,
            QualityDimension.EVIDENCE: 0.05
        }
    
    def assess_quality(self, evaluation_context: EvaluationContext) -> QualityMetrics:
        """综合评估答案质量"""
        metrics = QualityMetrics()
        
        # 相关性评估
        metrics.relevance_score = self.relevance_evaluator.evaluate_relevance(
            evaluation_context.question,
            evaluation_context.answer,
            evaluation_context.source_context
        )
        
        # 准确性评估
        metrics.accuracy_score = self.accuracy_evaluator.evaluate_accuracy(
            evaluation_context.answer,
            evaluation_context.source_context,
            evaluation_context.reference_answers
        )
        
        # 完整性评估
        metrics.completeness_score = self.completeness_evaluator.evaluate_completeness(
            evaluation_context.question,
            evaluation_context.answer,
            evaluation_context.question_type
        )
        
        # 清晰度评估
        metrics.clarity_score = self.clarity_evaluator.evaluate_clarity(
            evaluation_context.answer
        )
        
        # 连贯性评估（简单实现）
        metrics.coherence_score = self._evaluate_coherence(evaluation_context.answer)
        
        # 证据支持评估
        metrics.evidence_score = self._evaluate_evidence_support(
            evaluation_context.answer,
            evaluation_context.source_context
        )
        
        # 计算总分
        metrics.overall_score = self._calculate_overall_score(metrics)
        
        # 确定置信度等级
        metrics.confidence_level = self._determine_confidence_level(metrics.overall_score)
        
        # 识别问题和建议
        metrics.issues, metrics.suggestions = self._generate_feedback(metrics)
        
        return metrics
    
    def _evaluate_coherence(self, answer: str) -> float:
        """评估连贯性"""
        sentences = re.split(r'[。！？.!?]', answer)
        sentences = [s.strip() for s in sentences if s.strip()]
        
        if len(sentences) < 2:
            return 1.0
        
        # 简单的连贯性检查：相邻句子的词汇重叠
        coherence_scores = []
        for i in range(len(sentences) - 1):
            words1 = set(sentences[i].split())
            words2 = set(sentences[i + 1].split())
            
            if words1 and words2:
                overlap = len(words1.intersection(words2))
                union = len(words1.union(words2))
                coherence_scores.append(overlap / union)
        
        return statistics.mean(coherence_scores) if coherence_scores else 0.5
    
    def _evaluate_evidence_support(self, answer: str, context: List[Dict]) -> float:
        """评估证据支持"""
        if not context:
            return 0.5
        
        # 检查答案中是否引用了上下文
        evidence_indicators = ["根据", "如图", "视频中", "片段", "显示", "表明"]
        
        has_evidence = any(indicator in answer for indicator in evidence_indicators)
        
        if has_evidence:
            return 0.9
        else:
            return 0.6
    
    def _calculate_overall_score(self, metrics: QualityMetrics) -> float:
        """计算总体分数"""
        scores = {
            QualityDimension.RELEVANCE: metrics.relevance_score,
            QualityDimension.ACCURACY: metrics.accuracy_score,
            QualityDimension.COMPLETENESS: metrics.completeness_score,
            QualityDimension.CLARITY: metrics.clarity_score,
            QualityDimension.COHERENCE: metrics.coherence_score,
            QualityDimension.EVIDENCE: metrics.evidence_score
        }
        
        weighted_sum = sum(self.weights[dim] * scores[dim] for dim in scores)
        return min(weighted_sum, 1.0)
    
    def _determine_confidence_level(self, overall_score: float) -> str:
        """确定置信度等级"""
        if overall_score >= 0.8:
            return "high"
        elif overall_score >= 0.6:
            return "medium"
        else:
            return "low"
    
    def _generate_feedback(self, metrics: QualityMetrics) -> Tuple[List[str], List[str]]:
        """生成反馈意见"""
        issues = []
        suggestions = []
        
        # 基于各维度分数生成反馈
        if metrics.relevance_score < 0.6:
            issues.append("答案与问题相关性不足")
            suggestions.append("请确保答案直接回应问题的核心要点")
        
        if metrics.accuracy_score < 0.6:
            issues.append("答案准确性有待提高")
            suggestions.append("请基于可靠的信息来源提供答案")
        
        if metrics.completeness_score < 0.6:
            issues.append("答案不够完整")
            suggestions.append("请提供更全面的信息覆盖问题的各个方面")
        
        if metrics.clarity_score < 0.6:
            issues.append("答案表达不够清晰")
            suggestions.append("请使用更简洁明了的语言表达")
        
        if metrics.coherence_score < 0.6:
            issues.append("答案逻辑连贯性不佳")
            suggestions.append("请确保答案各部分之间逻辑关系清晰")
        
        if metrics.evidence_score < 0.6:
            issues.append("缺乏足够的证据支持")
            suggestions.append("请在答案中引用具体的证据和来源")
        
        return issues, suggestions


def main():
    """测试函数"""
    assessor = QualityAssessor()
    
    # 测试评估
    context = EvaluationContext(
        question="什么是深度学习？",
        answer="深度学习是机器学习的一个分支，它使用多层神经网络来学习数据的复杂表示。通过层层抽象，深度学习能够自动发现数据中的模式和特征，在图像识别、自然语言处理等领域取得了突破性进展。",
        source_context=[
            {"text": "深度学习使用神经网络进行学习", "start_time": 10.0},
            {"text": "多层网络结构是深度学习的核心", "start_time": 25.0}
        ],
        question_type="factual"
    )
    
    metrics = assessor.assess_quality(context)
    
    print("质量评估结果:")
    print(f"相关性: {metrics.relevance_score:.3f}")
    print(f"准确性: {metrics.accuracy_score:.3f}")
    print(f"完整性: {metrics.completeness_score:.3f}")
    print(f"清晰度: {metrics.clarity_score:.3f}")
    print(f"连贯性: {metrics.coherence_score:.3f}")
    print(f"证据支持: {metrics.evidence_score:.3f}")
    print(f"总体分数: {metrics.overall_score:.3f}")
    print(f"置信度: {metrics.confidence_level}")
    print(f"问题: {metrics.issues}")
    print(f"建议: {metrics.suggestions}")


if __name__ == "__main__":
    main()