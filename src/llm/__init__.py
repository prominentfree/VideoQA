"""
LLM集成模块
提供大语言模型集成和智能问答功能
"""

from .client_manager import (
    LLMClientManager, LLMRequest, LLMResponse, 
    APIConfig, OpenAIClient, OllamaClient
)

from .prompt_engine import (
    PromptEngine, QuestionType, PromptTemplate,
    ContextInfo, QuestionClassifier
)

from .conversation_manager import (
    ConversationManager, ConversationSession, 
    ConversationTurn, ConversationMemory
)

from .quality_assessor import (
    QualityAssessor, QualityMetrics, QualityDimension,
    EvaluationContext
)

from .qa_pipeline import (
    VideoQAPipeline, QARequest, QAResponse,
    AdvancedFeatures
)

__all__ = [
    # 客户端管理
    'LLMClientManager', 'LLMRequest', 'LLMResponse', 
    'APIConfig', 'OpenAIClient', 'OllamaClient',
    
    # Prompt工程
    'PromptEngine', 'QuestionType', 'PromptTemplate',
    'ContextInfo', 'QuestionClassifier',
    
    # 对话管理
    'ConversationManager', 'ConversationSession', 
    'ConversationTurn', 'ConversationMemory',
    
    # 质量评估
    'QualityAssessor', 'QualityMetrics', 'QualityDimension',
    'EvaluationContext',
    
    # 主管道
    'VideoQAPipeline', 'QARequest', 'QAResponse',
    'AdvancedFeatures'
]