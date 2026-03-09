"""
动态prompt工程模块
根据问题类型和上下文自适应调整prompt模板
"""
import re
import json
from enum import Enum
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from pathlib import Path
import logging

from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QuestionType(Enum):
    """问题类型枚举"""
    FACTUAL = "factual"          # 事实性问题
    ANALYTICAL = "analytical"    # 分析性问题
    TEMPORAL = "temporal"        # 时间相关问题
    COMPARATIVE = "comparative"  # 比较性问题
    SUMMARIZATION = "summarization"  # 总结性问题
    GENERAL = "general"          # 一般性问题


@dataclass
class PromptTemplate:
    """Prompt模板数据结构"""
    name: str
    system_prompt: str
    user_template: str
    question_types: List[QuestionType]
    context_requirements: List[str]
    examples: List[Dict[str, str]] = None


@dataclass
class ContextInfo:
    """上下文信息数据结构"""
    video_segments: List[Dict] = None
    search_results: List[Dict] = None
    conversation_history: List[Dict] = None
    user_profile: Dict = None
    current_timestamp: float = None


class QuestionClassifier:
    """问题分类器"""
    
    def __init__(self):
        # 问题类型的关键词模式
        self.patterns = {
            QuestionType.FACTUAL: [
                r'\b(什么是|什么叫|定义|概念|含义)\b',
                r'\b(who|what|where|when|which)\b',
                r'\b(谁|什么|哪里|什么时候|哪个)\b'
            ],
            QuestionType.ANALYTICAL: [
                r'\b(为什么|怎么样|如何|原因|机制|原理)\b',
                r'\b(why|how|mechanism|principle|reason)\b',
                r'\b(分析|解释|说明)\b'
            ],
            QuestionType.TEMPORAL: [
                r'\b(之前|之后|同时|接下来|然后|最终)\b',
                r'\b(before|after|during|next|then|finally)\b',
                r'\b(时间|顺序|步骤|过程)\b'
            ],
            QuestionType.COMPARATIVE: [
                r'\b(对比|比较|差异|相同|不同|区别)\b',
                r'\b(compare|contrast|difference|similar|versus)\b',
                r'\b(更好|更差|优势|劣势)\b'
            ],
            QuestionType.SUMMARIZATION: [
                r'\b(总结|概括|要点|主要内容|核心)\b',
                r'\b(summary|summarize|main|key|overview)\b',
                r'\b(整体|全部|所有)\b'
            ]
        }
    
    def classify_question(self, question: str) -> QuestionType:
        """分类问题类型"""
        question_lower = question.lower()
        
        # 计算每种类型的匹配分数
        scores = {}
        for q_type, patterns in self.patterns.items():
            score = 0
            for pattern in patterns:
                matches = re.findall(pattern, question_lower)
                score += len(matches)
            scores[q_type] = score
        
        # 返回得分最高的类型
        if max(scores.values()) > 0:
            return max(scores.items(), key=lambda x: x[1])[0]
        else:
            return QuestionType.GENERAL


class PromptTemplateManager:
    """Prompt模板管理器"""
    
    def __init__(self):
        self.templates: Dict[QuestionType, PromptTemplate] = {}
        self.load_default_templates()
        
    def load_default_templates(self):
        """加载默认模板"""
        # 事实性问题模板
        factual_template = PromptTemplate(
            name="factual_qa",
            system_prompt="""你是一个专业的视频内容分析助手。你的任务是基于提供的视频片段内容回答用户的事实性问题。

回答要求：
1. 直接、准确地回答问题
2. 基于视频内容，不要添加外部知识
3. 如果视频中没有相关信息，请明确说明
4. 保持回答简洁明了

请始终引用具体的视频片段作为证据支持你的回答。""",
            user_template="""基于以下视频内容回答问题：

{context}

问题：{question}

请基于上述视频片段内容回答，并指出信息来源的具体时间段。""",
            question_types=[QuestionType.FACTUAL],
            context_requirements=["video_segments"]
        )
        
        # 分析性问题模板
        analytical_template = PromptTemplate(
            name="analytical_qa",
            system_prompt="""你是一个深度分析专家。你需要基于视频内容进行深入的分析和推理来回答问题。

分析要求：
1. 提供深入的分析和解释
2. 结合多个视频片段的信息进行综合推理
3. 解释因果关系和内在逻辑
4. 提供有见地的观点

请确保你的分析建立在视频内容的基础上，避免过度推测。""",
            user_template="""请基于以下视频内容进行深入分析：

{context}

分析问题：{question}

请提供详细的分析，包括：
1. 现象描述
2. 原因分析
3. 相关证据
4. 结论推导""",
            question_types=[QuestionType.ANALYTICAL],
            context_requirements=["video_segments", "search_results"]
        )
        
        # 时间相关问题模板
        temporal_template = PromptTemplate(
            name="temporal_qa",
            system_prompt="""你是一个专门处理时间序列问题的助手。你需要特别关注事件的时间顺序、发展过程和时间关系。

回答要求：
1. 明确标注时间信息
2. 描述事件的先后顺序
3. 解释时间关系和发展过程
4. 提供准确的时间戳引用

请特别注意视频中的时间线索和顺序关系。""",
            user_template="""基于以下按时间排序的视频内容：

{context}

时间相关问题：{question}

请回答问题，并特别注意：
1. 事件发生的时间顺序
2. 相关的时间戳信息
3. 过程的发展阶段
4. 时间关系的说明""",
            question_types=[QuestionType.TEMPORAL],
            context_requirements=["video_segments"]
        )
        
        # 比较性问题模板
        comparative_template = PromptTemplate(
            name="comparative_qa",
            system_prompt="""你是一个比较分析专家。你需要识别、比较和对比视频中的不同元素、概念或观点。

比较要求：
1. 明确识别比较对象
2. 列出相同点和不同点
3. 提供客观的比较分析
4. 给出基于证据的结论

请确保比较建立在具体的视频内容基础上。""",
            user_template="""基于以下视频内容进行比较分析：

{context}

比较问题：{question}

请提供详细的比较分析，包括：
1. 比较对象的识别
2. 相似点分析
3. 差异点分析
4. 综合评价和结论""",
            question_types=[QuestionType.COMPARATIVE],
            context_requirements=["video_segments", "search_results"]
        )
        
        # 总结性问题模板
        summarization_template = PromptTemplate(
            name="summarization_qa",
            system_prompt="""你是一个内容总结专家。你需要从大量视频内容中提取关键信息，形成简洁而全面的总结。

总结要求：
1. 抓住核心要点
2. 保持逻辑结构清晰
3. 覆盖主要内容
4. 避免冗余信息

请确保总结准确反映视频的主要内容。""",
            user_template="""请基于以下视频内容进行总结：

{context}

总结要求：{question}

请提供结构化的总结，包括：
1. 主要内容概述
2. 关键要点列举
3. 重要结论提炼
4. 整体脉络梳理""",
            question_types=[QuestionType.SUMMARIZATION],
            context_requirements=["video_segments", "search_results"]
        )
        
        # 一般性问题模板
        general_template = PromptTemplate(
            name="general_qa",
            system_prompt="""你是一个智能视频问答助手。你需要基于视频内容回答各种类型的问题。

回答原则：
1. 以视频内容为准
2. 回答要准确、有用
3. 根据问题调整回答风格
4. 承认知识边界

如果视频内容不足以回答问题，请诚实说明。""",
            user_template="""基于以下视频内容：

{context}

问题：{question}

请基于视频内容提供有帮助的回答。如果内容不足，请说明需要什么额外信息。""",
            question_types=[QuestionType.GENERAL],
            context_requirements=["video_segments"]
        )
        
        # 注册模板
        templates = [
            factual_template, analytical_template, temporal_template,
            comparative_template, summarization_template, general_template
        ]
        
        for template in templates:
            for q_type in template.question_types:
                self.templates[q_type] = template
    
    def get_template(self, question_type: QuestionType) -> PromptTemplate:
        """获取指定类型的模板"""
        return self.templates.get(question_type, self.templates[QuestionType.GENERAL])


class ContextFormatter:
    """上下文格式化器"""
    
    def format_video_segments(self, segments: List[Dict]) -> str:
        """格式化视频片段"""
        if not segments:
            return "暂无相关视频片段。"
        
        formatted_segments = []
        for i, segment in enumerate(segments):
            start_time = segment.get('start_time', 0)
            end_time = segment.get('end_time', 0)
            text = segment.get('text', '')
            
            segment_text = f"片段 {i+1} ({start_time:.1f}s - {end_time:.1f}s):\n{text}"
            formatted_segments.append(segment_text)
        
        return "\n\n".join(formatted_segments)
    
    def format_search_results(self, results: List[Dict]) -> str:
        """格式化搜索结果"""
        if not results:
            return ""
        
        formatted_results = []
        for i, result in enumerate(results):
            text = result.get('text', '')
            score = result.get('similarity_score', 0)
            metadata = result.get('metadata', {})
            
            result_text = f"相关内容 {i+1} (相似度: {score:.3f}):\n{text[:200]}..."
            if 'video_path' in metadata:
                result_text += f"\n来源: {metadata['video_path']}"
            
            formatted_results.append(result_text)
        
        return "\n\n".join(formatted_results)
    
    def format_conversation_history(self, history: List[Dict], max_turns: int = 3) -> str:
        """格式化对话历史"""
        if not history:
            return ""
        
        recent_history = history[-max_turns*2:]  # 最近几轮对话
        formatted_history = []
        
        for msg in recent_history:
            role = msg.get('role', '')
            content = msg.get('content', '')
            
            if role == 'user':
                formatted_history.append(f"用户: {content}")
            elif role == 'assistant':
                formatted_history.append(f"助手: {content}")
        
        if formatted_history:
            return "对话历史:\n" + "\n".join(formatted_history) + "\n\n"
        return ""
    
    def build_context(self, context_info: ContextInfo, 
                     context_requirements: List[str]) -> str:
        """构建完整的上下文"""
        context_parts = []
        
        # 对话历史（如果需要）
        if "conversation_history" in context_requirements and context_info.conversation_history:
            history_text = self.format_conversation_history(context_info.conversation_history)
            if history_text:
                context_parts.append(history_text)
        
        # 视频片段（主要内容）
        if "video_segments" in context_requirements and context_info.video_segments:
            segments_text = self.format_video_segments(context_info.video_segments)
            context_parts.append(f"视频内容:\n{segments_text}")
        
        # 搜索结果（补充信息）
        if "search_results" in context_requirements and context_info.search_results:
            results_text = self.format_search_results(context_info.search_results)
            if results_text:
                context_parts.append(f"补充信息:\n{results_text}")
        
        return "\n\n" + "="*50 + "\n\n".join(context_parts) if context_parts else "暂无相关内容。"


class PromptEngine:
    """动态prompt引擎主类"""
    
    def __init__(self):
        self.classifier = QuestionClassifier()
        self.template_manager = PromptTemplateManager()
        self.context_formatter = ContextFormatter()
        
    def generate_prompt(self, question: str, context_info: ContextInfo) -> Dict[str, Any]:
        """生成完整的prompt"""
        # 分类问题
        question_type = self.classifier.classify_question(question)
        logger.info(f"问题分类: {question_type.value}")
        
        # 获取模板
        template = self.template_manager.get_template(question_type)
        
        # 构建上下文
        context_text = self.context_formatter.build_context(
            context_info, template.context_requirements
        )
        
        # 格式化用户消息
        user_message = template.user_template.format(
            context=context_text,
            question=question
        )
        
        # 构建消息列表
        messages = [
            {"role": "system", "content": template.system_prompt},
            {"role": "user", "content": user_message}
        ]
        
        # 添加对话历史（如果有）
        if context_info.conversation_history:
            # 在系统消息和当前用户消息之间插入历史
            history_messages = context_info.conversation_history[-6:]  # 最近3轮对话
            messages = [messages[0]] + history_messages + [messages[1]]
        
        return {
            "messages": messages,
            "question_type": question_type.value,
            "template_name": template.name,
            "context_length": len(context_text)
        }
    
    def enhance_prompt_with_examples(self, messages: List[Dict], 
                                   question_type: QuestionType) -> List[Dict]:
        """使用示例增强prompt"""
        template = self.template_manager.get_template(question_type)
        
        if template.examples:
            # 在系统消息后添加示例
            enhanced_messages = [messages[0]]  # 系统消息
            
            for example in template.examples[:2]:  # 最多2个示例
                enhanced_messages.append({"role": "user", "content": example["question"]})
                enhanced_messages.append({"role": "assistant", "content": example["answer"]})
            
            enhanced_messages.extend(messages[1:])  # 其余消息
            return enhanced_messages
        
        return messages


def main():
    """测试函数"""
    engine = PromptEngine()
    
    # 测试问题分类
    test_questions = [
        "什么是深度学习？",
        "为什么神经网络能够学习复杂模式？",
        "在视频的第一部分之后发生了什么？",
        "比较监督学习和无监督学习的区别",
        "请总结这个视频的主要内容"
    ]
    
    for question in test_questions:
        q_type = engine.classifier.classify_question(question)
        print(f"问题: {question}")
        print(f"分类: {q_type.value}")
        print()
    
    # 测试prompt生成
    context_info = ContextInfo(
        video_segments=[
            {
                "start_time": 0.0,
                "end_time": 30.0,
                "text": "深度学习是机器学习的一个分支，它使用多层神经网络来学习数据的复杂表示。"
            }
        ]
    )
    
    question = "什么是深度学习？"
    prompt_data = engine.generate_prompt(question, context_info)
    
    print("生成的prompt:")
    for msg in prompt_data["messages"]:
        print(f"{msg['role']}: {msg['content'][:100]}...")
    print()
    print(f"问题类型: {prompt_data['question_type']}")
    print(f"模板名称: {prompt_data['template_name']}")


if __name__ == "__main__":
    main()