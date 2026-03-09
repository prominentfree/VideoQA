"""
文本嵌入模块
支持多语言embedding，实现分层嵌入策略
"""
import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Union, Optional, Tuple
import logging
from pathlib import Path
import pickle
import time
from dataclasses import dataclass

from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """嵌入结果数据结构"""
    embeddings: np.ndarray
    texts: List[str]
    model_name: str
    embedding_time: float
    chunk_info: Optional[List[Dict]] = None


class MultiLevelTextProcessor:
    """多层级文本处理器，支持句子级和块级处理"""
    
    def __init__(self, chunk_size: int = 100, overlap: int = 20):
        self.chunk_size = chunk_size
        self.overlap = overlap
        
    def split_into_sentences(self, text: str) -> List[str]:
        """将文本分割为句子"""
        # 简单的句子分割，可以根据需要使用更复杂的NLP工具
        import re
        
        # 中英文标点符号分割
        sentence_endings = r'[。！？!?\.]\s*'
        sentences = re.split(sentence_endings, text)
        
        # 清理空句子和过短句子
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if len(sentence) > 5:  # 最少5个字符
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    def create_chunks_with_overlap(self, sentences: List[str]) -> List[Dict]:
        """创建带重叠的文本块"""
        chunks = []
        current_chunk = []
        current_length = 0
        
        for i, sentence in enumerate(sentences):
            sentence_length = len(sentence)
            
            # 如果当前块太大，创建新块
            if current_length + sentence_length > self.chunk_size and current_chunk:
                chunk_text = ' '.join(current_chunk)
                chunks.append({
                    'text': chunk_text,
                    'start_sentence': i - len(current_chunk),
                    'end_sentence': i - 1,
                    'sentence_count': len(current_chunk),
                    'char_count': current_length
                })
                
                # 保留重叠部分
                overlap_count = min(self.overlap, len(current_chunk))
                current_chunk = current_chunk[-overlap_count:] if overlap_count > 0 else []
                current_length = sum(len(s) for s in current_chunk)
            
            current_chunk.append(sentence)
            current_length += sentence_length
        
        # 添加最后一个块
        if current_chunk:
            chunk_text = ' '.join(current_chunk)
            chunks.append({
                'text': chunk_text,
                'start_sentence': len(sentences) - len(current_chunk),
                'end_sentence': len(sentences) - 1,
                'sentence_count': len(current_chunk),
                'char_count': current_length
            })
        
        return chunks
    
    def process_text(self, text: str) -> Tuple[List[str], List[Dict]]:
        """处理文本，返回句子列表和块信息"""
        sentences = self.split_into_sentences(text)
        chunks = self.create_chunks_with_overlap(sentences)
        
        return sentences, chunks


class EmbeddingManager:
    """嵌入管理器，支持多种embedding模型"""
    
    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.EMBEDDING_MODEL
        self.model = None
        self.device = "cuda" if torch.cuda.is_available() and config.USE_GPU else "cpu"
        self.text_processor = MultiLevelTextProcessor()
        
        # 模型缓存
        # self.cache_dir = Path(config.DATA_DIR) / "model_cache"
        self.cache_dir = Path(config.EMBEDDING_MODEL_CACHE_DIR)
        self.cache_dir.mkdir(exist_ok=True)
        
        # 设置镜像源
        self._setup_mirror_sources()
        
        logger.info(f"初始化嵌入管理器: 模型={self.model_name}, 设备={self.device}")
    
    def _setup_mirror_sources(self):
        """设置国内镜像源"""
        import os
        # 设置HuggingFace镜像源（如果网络有问题）
        # os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
        pass
    
    def load_model(self):
        """延迟加载embedding模型"""
        if self.model is None:
            try:
                logger.info(f"加载embedding模型: {self.model_name}")
                start_time = time.time()
                
                # 尝试多种加载方式
                model_loaded = False
                
                # 1. 尝试本地加载
                if self._try_load_local():
                    model_loaded = True
                
                # 2. 尝试使用镜像源下载
                if not model_loaded:
                    model_loaded = self._try_load_with_mirror()
                
                # 3. 回退到简单的本地模型
                if not model_loaded:
                    self._load_fallback_model()
                
                load_time = time.time() - start_time
                logger.info(f"模型加载完成，耗时: {load_time:.2f}s")
                
            except Exception as e:
                logger.error(f"模型加载失败: {e}")
                raise
    
    def _try_load_local(self) -> bool:
        """尝试本地加载模型"""
        print("尝试本地加载模型")
        try:
            # 检查本地是否有缓存的模型
            # local_model_path = self.cache_dir / self.model_name.replace("/", "_")
            local_model_path = self.cache_dir
            if local_model_path.exists():
                logger.info(f"发现本地模型，加载中: {local_model_path}")
                self.model = SentenceTransformer(str(local_model_path), device=self.device)
                return True
        except Exception as e:
            logger.debug(f"本地模型加载失败: {e}")
        return False
    
    def _try_load_with_mirror(self) -> bool:
        """尝试使用镜像源下载模型"""
        try:
            # 设置环境变量使用镜像源
            import os
            original_endpoint = os.environ.get('HF_ENDPOINT')
            os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
            
            logger.info("尝试使用镜像源下载模型...")
            self.model = SentenceTransformer(
                self.model_name,
                device=self.device,
                cache_folder=str(self.cache_dir)
            )
            
            # 恢复原始设置
            if original_endpoint:
                os.environ['HF_ENDPOINT'] = original_endpoint
            else:
                os.environ.pop('HF_ENDPOINT', None)
            
            return True
        except Exception as e:
            logger.debug(f"镜像源下载失败: {e}")
            # 恢复原始设置
            import os
            if 'HF_ENDPOINT' in os.environ:
                os.environ.pop('HF_ENDPOINT', None)
        return False
    
    def _load_fallback_model(self):
        """加载回退模型（简单的词向量模型）"""
        logger.warning("无法下载预训练模型，使用简单的回退模型")
        try:
            # 使用transformers直接加载模型
            from transformers import AutoTokenizer, AutoModel
            import torch.nn.functional as F
            
            # 使用一个轻量级的多语言模型
            model_name = "bert-base-multilingual-cased"
            
            class SimpleBertEmbedding:
                def __init__(self):
                    self.tokenizer = AutoTokenizer.from_pretrained(model_name)
                    self.model = AutoModel.from_pretrained(model_name)
                    self.model.eval()
                
                def encode(self, texts, **kwargs):
                    embeddings = []
                    for text in texts:
                        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
                        with torch.no_grad():
                            outputs = self.model(**inputs)
                            # 使用CLS token的embedding
                            embedding = outputs.last_hidden_state[:, 0, :].squeeze().numpy()
                            embeddings.append(embedding)
                    return np.array(embeddings)
            
            self.model = SimpleBertEmbedding()
            logger.info("回退模型加载成功")
            
        except Exception as e:
            logger.error(f"回退模型加载也失败: {e}")
            # 最后的回退：使用随机向量（仅用于测试）
            self._create_dummy_model()
    
    # def _create_dummy_model(self):
    #     """创建虚拟模型（仅用于测试，不推荐生产使用）"""
    #     logger.warning("创建虚拟embedding模型（仅用于测试）")
        
    #     class DummyEmbedding:
    #         def __init__(self, dim=384):
    #             self.dim = dim
    #             np.random.seed(42)  # 确保结果可重现
            
    #         def encode(self, texts, **kwargs):
    #             # 基于文本hash创建简单的向量表示
    #             embeddings = []
    #             for text in texts:
    #                 # 使用文本的hash值作为种子
    #                 seed = hash(text) % (2**31)
    #                 np.random.seed(seed)
    #                 embedding = np.random.normal(0, 1, self.dim)
    #                 # 归一化
    #                 embedding = embedding / np.linalg.norm(embedding)
    #                 embeddings.append(embedding)
    #             return np.array(embeddings)
        
    #     self.model = DummyEmbedding()
    #     logger.info("虚拟模型创建完成（维度: 384）")
    
    def encode_texts(self, texts: List[str], batch_size: int = None) -> np.ndarray:
        """批量编码文本为向量"""
        self.load_model()
        
        if batch_size is None:
            batch_size = config.BATCH_SIZE
        
        start_time = time.time()
        
        try:
            # 使用SentenceTransformer的批量编码
            embeddings = self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=len(texts) > 10,
                convert_to_numpy=True,
                normalize_embeddings=True  # 归一化向量，提升检索效果
            )
            
            encoding_time = time.time() - start_time
            logger.info(f"编码完成: {len(texts)}个文本, 耗时: {encoding_time:.2f}s")
            
            return embeddings
            
        except Exception as e:
            logger.error(f"文本编码失败: {e}")
            raise
    
    def create_sentence_embeddings(self, text: str) -> EmbeddingResult:
        """创建句子级别的嵌入"""
        start_time = time.time()
        
        sentences, _ = self.text_processor.process_text(text)
        
        if not sentences:
            logger.warning("未找到有效句子")
            return EmbeddingResult(
                embeddings=np.array([]),
                texts=[],
                model_name=self.model_name,
                embedding_time=0
            )
        
        embeddings = self.encode_texts(sentences)
        
        total_time = time.time() - start_time
        
        return EmbeddingResult(
            embeddings=embeddings,
            texts=sentences,
            model_name=self.model_name,
            embedding_time=total_time
        )
    
    def create_chunk_embeddings(self, text: str) -> EmbeddingResult:
        """创建块级别的嵌入"""
        start_time = time.time()
        
        _, chunks = self.text_processor.process_text(text)
        
        if not chunks:
            logger.warning("未找到有效文本块")
            return EmbeddingResult(
                embeddings=np.array([]),
                texts=[],
                model_name=self.model_name,
                embedding_time=0,
                chunk_info=[]
            )
        
        chunk_texts = [chunk['text'] for chunk in chunks]
        embeddings = self.encode_texts(chunk_texts)
        
        total_time = time.time() - start_time
        
        return EmbeddingResult(
            embeddings=embeddings,
            texts=chunk_texts,
            model_name=self.model_name,
            embedding_time=total_time,
            chunk_info=chunks
        )
    
    def create_hierarchical_embeddings(self, text: str) -> Dict[str, EmbeddingResult]:
        """创建分层嵌入（句子级 + 块级）"""
        logger.info("开始创建分层嵌入")
        
        sentence_result = self.create_sentence_embeddings(text)
        chunk_result = self.create_chunk_embeddings(text)
        
        total_time = sentence_result.embedding_time + chunk_result.embedding_time
        
        logger.info(f"分层嵌入创建完成: 句子{len(sentence_result.texts)}个, 块{len(chunk_result.texts)}个, 总耗时: {total_time:.2f}s")
        
        return {
            'sentence_level': sentence_result,
            'chunk_level': chunk_result
        }
    
    def save_embeddings(self, embeddings: EmbeddingResult, save_path: str):
        """保存嵌入结果到文件"""
        save_data = {
            'embeddings': embeddings.embeddings,
            'texts': embeddings.texts,
            'model_name': embeddings.model_name,
            'embedding_time': embeddings.embedding_time,
            'chunk_info': embeddings.chunk_info,
            'save_timestamp': time.time()
        }
        
        with open(save_path, 'wb') as f:
            pickle.dump(save_data, f)
        
        logger.info(f"嵌入结果已保存: {save_path}")
    
    def load_embeddings(self, load_path: str) -> EmbeddingResult:
        """从文件加载嵌入结果"""
        with open(load_path, 'rb') as f:
            save_data = pickle.load(f)
        
        return EmbeddingResult(
            embeddings=save_data['embeddings'],
            texts=save_data['texts'],
            model_name=save_data['model_name'],
            embedding_time=save_data['embedding_time'],
            chunk_info=save_data.get('chunk_info')
        )


class BatchEmbeddingProcessor:
    """批量嵌入处理器，支持大规模文本处理"""
    
    def __init__(self, embedding_manager: EmbeddingManager = None):
        self.embedding_manager = embedding_manager or EmbeddingManager()
        
    def process_video_transcripts(self, transcript_data: List[Dict]) -> Dict[str, EmbeddingResult]:
        """处理视频转录数据，创建嵌入"""
        all_texts = []
        text_metadata = []
        
        # 收集所有文本
        for video_data in transcript_data:
            if 'aligned_segments' in video_data:
                for segment in video_data['aligned_segments']:
                    text = segment.get('transcript_text', '').strip()
                    if text:
                        all_texts.append(text)
                        text_metadata.append({
                            'video_path': video_data.get('video_path', ''),
                            'segment_id': segment.get('segment_id', 0),
                            'start_time': segment.get('start_time', 0),
                            'end_time': segment.get('end_time', 0),
                            'keyframe_path': segment.get('keyframe_path', '')
                        })
        
        if not all_texts:
            logger.warning("未找到有效的转录文本")
            return {}
        
        logger.info(f"开始处理 {len(all_texts)} 个视频片段的文本")
        
        # 合并所有文本进行处理
        combined_text = ' '.join(all_texts)
        
        # 创建分层嵌入
        hierarchical_embeddings = self.embedding_manager.create_hierarchical_embeddings(combined_text)
        
        # 添加元数据
        for level, embedding_result in hierarchical_embeddings.items():
            # 这里可以根据需要为每个嵌入向量添加对应的元数据
            logger.info(f"{level}: {len(embedding_result.texts)} 个文本单元")
        
        return hierarchical_embeddings


def main():
    """测试函数"""
    # 测试嵌入管理器
    embedding_manager = EmbeddingManager()
    
    test_text = """
    这是一个测试文本。我们要测试多语言嵌入功能。
    This is a test text. We are testing multilingual embedding capabilities.
    系统需要支持中英文混合的文本处理。The system needs to support mixed Chinese and English text processing.
    """
    
    # 测试分层嵌入
    results = embedding_manager.create_hierarchical_embeddings(test_text)
    
    print("嵌入测试结果:")
    for level, result in results.items():
        print(f"{level}: {result.embeddings.shape}, 文本数量: {len(result.texts)}")
        print(f"处理时间: {result.embedding_time:.2f}s")
        if result.texts:
            print(f"示例文本: {result.texts[0][:50]}...")
        print()


if __name__ == "__main__":
    main()