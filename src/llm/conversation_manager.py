"""
对话历史管理模块
实现多轮对话记忆和上下文管理
"""
import json
import time
import uuid
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import logging

from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ConversationTurn:
    """对话轮次数据结构"""
    turn_id: str
    timestamp: float
    user_input: str
    assistant_response: str
    question_type: str
    context_used: Dict[str, Any]
    response_time: float
    confidence_score: float = 0.0
    user_feedback: Optional[str] = None


@dataclass
class ConversationSession:
    """对话会话数据结构"""
    session_id: str
    user_id: str
    start_time: float
    last_activity: float
    turns: List[ConversationTurn]
    session_context: Dict[str, Any]
    total_turns: int = 0
    session_status: str = "active"  # active, paused, ended


class ConversationMemory:
    """对话记忆管理器"""
    
    def __init__(self, max_turns_in_memory: int = 10, 
                 context_window_size: int = 6):
        self.max_turns_in_memory = max_turns_in_memory
        self.context_window_size = context_window_size
        
    def extract_key_topics(self, turns: List[ConversationTurn]) -> List[str]:
        """从对话中提取关键主题"""
        topics = []
        
        for turn in turns:
            # 简单的关键词提取
            user_words = turn.user_input.lower().split()
            assistant_words = turn.assistant_response.lower().split()
            
            # 提取可能的主题词（长度>3的词）
            candidate_topics = [word for word in user_words + assistant_words 
                              if len(word) > 3 and word.isalpha()]
            
            topics.extend(candidate_topics)
        
        # 统计频次并返回最频繁的主题
        topic_counts = {}
        for topic in topics:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
        
        # 返回出现次数>=2的主题
        frequent_topics = [topic for topic, count in topic_counts.items() 
                         if count >= 2]
        
        return frequent_topics[:5]  # 最多返回5个主题
    
    def get_relevant_context(self, current_question: str, 
                           turns: List[ConversationTurn]) -> List[Dict[str, str]]:
        """获取与当前问题相关的历史上下文"""
        if not turns:
            return []
        
        # 获取最近的几轮对话
        recent_turns = turns[-self.context_window_size:]
        
        context_messages = []
        for turn in recent_turns:
            context_messages.append({
                "role": "user",
                "content": turn.user_input
            })
            context_messages.append({
                "role": "assistant", 
                "content": turn.assistant_response
            })
        
        return context_messages
    
    def should_include_long_term_context(self, current_question: str,
                                       session: ConversationSession) -> bool:
        """判断是否需要包含长期上下文"""
        if len(session.turns) < 3:
            return False
        
        # 检查是否提到了之前讨论的主题
        topics = self.extract_key_topics(session.turns)
        current_words = current_question.lower().split()
        
        for topic in topics:
            if topic in current_words:
                return True
        
        return False
    
    def compress_old_context(self, turns: List[ConversationTurn]) -> str:
        """压缩旧的对话内容为摘要"""
        if len(turns) <= self.max_turns_in_memory:
            return ""
        
        old_turns = turns[:-self.max_turns_in_memory]
        topics = self.extract_key_topics(old_turns)
        
        summary = f"之前的对话主要讨论了以下主题：{', '.join(topics)}"
        return summary


class ConversationPersistence:
    """对话持久化管理"""
    
    def __init__(self, storage_dir: str = None):
        self.storage_dir = Path(storage_dir or config.DATA_DIR) / "chat_history"
        self.storage_dir.mkdir(exist_ok=True)
        
    def save_session(self, session: ConversationSession):
        """保存对话会话"""
        session_file = self.storage_dir / f"{session.session_id}.json"
        
        try:
            session_data = asdict(session)
            with open(session_file, 'w', encoding='utf-8') as f:
                json.dump(session_data, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error(f"保存对话会话失败: {e}")
    
    def load_session(self, session_id: str) -> Optional[ConversationSession]:
        """加载对话会话"""
        session_file = self.storage_dir / f"{session_id}.json"
        
        if not session_file.exists():
            return None
        
        try:
            with open(session_file, 'r', encoding='utf-8') as f:
                session_data = json.load(f)
            
            # 重构对话轮次
            turns = []
            for turn_data in session_data.get('turns', []):
                turn = ConversationTurn(**turn_data)
                turns.append(turn)
            
            session_data['turns'] = turns
            return ConversationSession(**session_data)
            
        except Exception as e:
            logger.error(f"加载对话会话失败: {e}")
            return None
    
    def list_user_sessions(self, user_id: str) -> List[str]:
        """列出用户的所有会话"""
        sessions = []
        
        for session_file in self.storage_dir.glob("*.json"):
            try:
                with open(session_file, 'r', encoding='utf-8') as f:
                    session_data = json.load(f)
                    if session_data.get('user_id') == user_id:
                        sessions.append(session_data['session_id'])
            except Exception:
                continue
        
        return sessions
    
    def cleanup_old_sessions(self, days_old: int = 30):
        """清理旧的会话数据"""
        cutoff_time = time.time() - (days_old * 24 * 3600)
        
        for session_file in self.storage_dir.glob("*.json"):
            try:
                with open(session_file, 'r', encoding='utf-8') as f:
                    session_data = json.load(f)
                    
                if session_data.get('last_activity', 0) < cutoff_time:
                    session_file.unlink()
                    logger.info(f"清理旧会话: {session_file.name}")
                    
            except Exception as e:
                logger.warning(f"清理会话时出错: {e}")


class ConversationAnalyzer:
    """对话分析器"""
    
    def analyze_conversation_quality(self, session: ConversationSession) -> Dict[str, Any]:
        """分析对话质量"""
        if not session.turns:
            return {"quality_score": 0, "issues": ["无对话内容"]}
        
        total_turns = len(session.turns)
        avg_response_time = sum(turn.response_time for turn in session.turns) / total_turns
        avg_confidence = sum(turn.confidence_score for turn in session.turns) / total_turns
        
        # 统计用户反馈
        feedback_turns = [turn for turn in session.turns if turn.user_feedback]
        positive_feedback = len([turn for turn in feedback_turns 
                               if "满意" in turn.user_feedback or "好" in turn.user_feedback])
        
        # 计算质量分数
        quality_score = 0.0
        
        # 响应时间得分（快速响应加分）
        if avg_response_time < 2.0:
            quality_score += 0.3
        elif avg_response_time < 5.0:
            quality_score += 0.2
        
        # 置信度得分
        quality_score += min(avg_confidence, 0.4)
        
        # 用户反馈得分
        if feedback_turns:
            feedback_score = positive_feedback / len(feedback_turns)
            quality_score += feedback_score * 0.3
        
        # 对话连贯性得分（简单评估）
        if total_turns > 1:
            # 检查是否有上下文相关的对话
            context_score = self._assess_context_coherence(session.turns)
            quality_score += context_score * 0.2
        
        # 识别问题
        issues = []
        if avg_response_time > 10.0:
            issues.append("响应时间过长")
        if avg_confidence < 0.5:
            issues.append("回答置信度偏低")
        if total_turns > 10 and not feedback_turns:
            issues.append("缺少用户反馈")
        
        return {
            "quality_score": min(quality_score, 1.0),
            "total_turns": total_turns,
            "avg_response_time": avg_response_time,
            "avg_confidence": avg_confidence,
            "feedback_ratio": len(feedback_turns) / total_turns if total_turns > 0 else 0,
            "issues": issues
        }
    
    def _assess_context_coherence(self, turns: List[ConversationTurn]) -> float:
        """评估上下文连贯性"""
        if len(turns) < 2:
            return 0.0
        
        coherence_score = 0.0
        
        for i in range(1, len(turns)):
            current_turn = turns[i]
            previous_turn = turns[i-1]
            
            # 简单的连贯性检查：当前问题是否引用了之前的内容
            current_words = set(current_turn.user_input.lower().split())
            previous_words = set(previous_turn.assistant_response.lower().split())
            
            # 计算词汇重叠
            overlap = len(current_words.intersection(previous_words))
            if overlap > 0:
                coherence_score += 1.0
        
        return min(coherence_score / (len(turns) - 1), 1.0)


class ConversationManager:
    """对话管理器主类"""
    
    def __init__(self):
        self.memory = ConversationMemory()
        self.persistence = ConversationPersistence()
        self.analyzer = ConversationAnalyzer()
        self.active_sessions: Dict[str, ConversationSession] = {}
        
    def start_session(self, user_id: str, 
                     session_context: Dict[str, Any] = None) -> str:
        """开始新的对话会话"""
        session_id = str(uuid.uuid4())
        current_time = time.time()
        
        session = ConversationSession(
            session_id=session_id,
            user_id=user_id,
            start_time=current_time,
            last_activity=current_time,
            turns=[],
            session_context=session_context or {},
            total_turns=0,
            session_status="active"
        )
        
        self.active_sessions[session_id] = session
        logger.info(f"启动新对话会话: {session_id} for user {user_id}")
        
        return session_id
    
    def add_turn(self, session_id: str, user_input: str, 
                assistant_response: str, question_type: str,
                context_used: Dict[str, Any], response_time: float,
                confidence_score: float = 0.0) -> str:
        """添加对话轮次"""
        session = self.get_session(session_id)
        if not session:
            raise ValueError(f"会话不存在: {session_id}")
        
        turn_id = str(uuid.uuid4())
        current_time = time.time()
        
        turn = ConversationTurn(
            turn_id=turn_id,
            timestamp=current_time,
            user_input=user_input,
            assistant_response=assistant_response,
            question_type=question_type,
            context_used=context_used,
            response_time=response_time,
            confidence_score=confidence_score
        )
        
        session.turns.append(turn)
        session.total_turns += 1
        session.last_activity = current_time
        
        # 保存会话
        self.persistence.save_session(session)
        
        logger.info(f"添加对话轮次: {turn_id} to session {session_id}")
        return turn_id
    
    def get_session(self, session_id: str) -> Optional[ConversationSession]:
        """获取对话会话"""
        # 首先检查活跃会话
        if session_id in self.active_sessions:
            return self.active_sessions[session_id]
        
        # 从存储中加载
        session = self.persistence.load_session(session_id)
        if session:
            self.active_sessions[session_id] = session
        
        return session
    
    def get_conversation_context(self, session_id: str, 
                               current_question: str) -> List[Dict[str, str]]:
        """获取对话上下文"""
        session = self.get_session(session_id)
        if not session:
            return []
        
        # 获取相关上下文
        context_messages = self.memory.get_relevant_context(
            current_question, session.turns
        )
        
        # 如果需要长期上下文，添加摘要
        if self.memory.should_include_long_term_context(current_question, session):
            summary = self.memory.compress_old_context(session.turns)
            if summary:
                context_messages.insert(0, {
                    "role": "system",
                    "content": f"对话背景: {summary}"
                })
        
        return context_messages
    
    def end_session(self, session_id: str):
        """结束对话会话"""
        session = self.get_session(session_id)
        if session:
            session.session_status = "ended"
            session.last_activity = time.time()
            
            # 保存并从活跃会话中移除
            self.persistence.save_session(session)
            if session_id in self.active_sessions:
                del self.active_sessions[session_id]
            
            logger.info(f"结束对话会话: {session_id}")
    
    def add_user_feedback(self, session_id: str, turn_id: str, feedback: str):
        """添加用户反馈"""
        session = self.get_session(session_id)
        if not session:
            return
        
        for turn in session.turns:
            if turn.turn_id == turn_id:
                turn.user_feedback = feedback
                self.persistence.save_session(session)
                logger.info(f"添加用户反馈: {turn_id}")
                break
    
    def get_session_analysis(self, session_id: str) -> Dict[str, Any]:
        """获取会话分析"""
        session = self.get_session(session_id)
        if not session:
            return {}
        
        return self.analyzer.analyze_conversation_quality(session)
    
    def cleanup_inactive_sessions(self, hours_inactive: int = 24):
        """清理不活跃的会话"""
        cutoff_time = time.time() - (hours_inactive * 3600)
        
        inactive_sessions = []
        for session_id, session in self.active_sessions.items():
            if session.last_activity < cutoff_time:
                inactive_sessions.append(session_id)
        
        for session_id in inactive_sessions:
            self.end_session(session_id)
        
        if inactive_sessions:
            logger.info(f"清理了 {len(inactive_sessions)} 个不活跃会话")


def main():
    """测试函数"""
    manager = ConversationManager()
    
    # 测试对话流程
    user_id = "test_user"
    session_id = manager.start_session(user_id, {"topic": "AI学习"})
    
    # 模拟几轮对话
    turn1_id = manager.add_turn(
        session_id=session_id,
        user_input="什么是深度学习？",
        assistant_response="深度学习是机器学习的一个分支，使用多层神经网络...",
        question_type="factual",
        context_used={"video_segments": 1},
        response_time=2.5,
        confidence_score=0.9
    )
    
    turn2_id = manager.add_turn(
        session_id=session_id,
        user_input="它与传统机器学习有什么区别？",
        assistant_response="深度学习与传统机器学习的主要区别在于...",
        question_type="comparative",
        context_used={"video_segments": 2, "search_results": 3},
        response_time=3.1,
        confidence_score=0.85
    )
    
    # 添加用户反馈
    manager.add_user_feedback(session_id, turn1_id, "回答很满意")
    
    # 获取对话上下文
    context = manager.get_conversation_context(session_id, "能否详细解释一下神经网络？")
    
    print("对话上下文:")
    for msg in context:
        print(f"{msg['role']}: {msg['content'][:50]}...")
    
    # 分析会话质量
    analysis = manager.get_session_analysis(session_id)
    print(f"\n会话质量分析: {analysis}")
    
    # 结束会话
    manager.end_session(session_id)


if __name__ == "__main__":
    main()