"""
FAISS向量数据库模块
实现高性能向量索引和检索功能
"""
import faiss
import numpy as np
import pickle
import time
from pathlib import Path
from typing import List, Dict, Tuple, Optional, Union
import logging
from dataclasses import dataclass
import json

from .embeddings import EmbeddingResult
from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    """搜索结果数据结构"""
    indices: List[int]
    distances: List[float]
    texts: List[str]
    metadata: List[Dict]
    search_time: float
    total_results: int


@dataclass
class IndexStats:
    """索引统计信息"""
    total_vectors: int
    dimension: int
    index_type: str
    build_time: float
    memory_usage_mb: float
    last_updated: float


class FAISSVectorStore:
    """FAISS向量存储和检索类"""
    
    def __init__(self, dimension: int = 384, index_type: str = "flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.index = None
        self.texts = []
        self.metadata = []
        self.build_time = 0
        
        # 存储路径
        self.store_dir = Path(config.DATA_DIR) / "vector_stores"
        self.store_dir.mkdir(exist_ok=True)
        
        logger.info(f"初始化FAISS向量存储: 维度={dimension}, 类型={index_type}")
    
    def _create_index(self, vectors: np.ndarray) -> faiss.Index:
        """根据配置创建FAISS索引"""
        n_vectors, dim = vectors.shape
        
        if self.index_type == "flat":
            # L2距离的平面索引，精确搜索
            index = faiss.IndexFlatL2(dim)
        elif self.index_type == "ivf":
            # 倒排索引，适合大规模数据
            nlist = min(100, max(1, n_vectors // 50))  # 动态计算聚类数
            quantizer = faiss.IndexFlatL2(dim)
            index = faiss.IndexIVFFlat(quantizer, dim, nlist)
        elif self.index_type == "hnsw":
            # 层次导航小世界图，快速近似搜索
            index = faiss.IndexHNSWFlat(dim, 32)
            index.hnsw.efConstruction = 40
            index.hnsw.efSearch = 16
        else:
            logger.warning(f"未知索引类型 {self.index_type}，使用默认flat索引")
            index = faiss.IndexFlatL2(dim)
        
        return index
    
    def build_index(self, embedding_result: EmbeddingResult, 
                   metadata: List[Dict] = None) -> bool:
        """构建向量索引"""
        start_time = time.time()
        
        if embedding_result.embeddings.size == 0:
            logger.error("嵌入向量为空，无法构建索引")
            return False
        
        vectors = embedding_result.embeddings.astype('float32')
        
        # 检查维度
        if vectors.shape[1] != self.dimension:
            logger.warning(f"向量维度不匹配: 期望{self.dimension}, 实际{vectors.shape[1]}")
            self.dimension = vectors.shape[1]
        
        try:
            # 创建索引
            self.index = self._create_index(vectors)
            
            # 训练索引（某些索引类型需要）
            if hasattr(self.index, 'train'):
                logger.info("训练FAISS索引...")
                self.index.train(vectors)
            
            # 添加向量
            logger.info(f"添加 {len(vectors)} 个向量到索引")
            self.index.add(vectors)
            
            # 存储文本和元数据
            self.texts = embedding_result.texts.copy()
            self.metadata = metadata or [{'index': i} for i in range(len(self.texts))]
            
            self.build_time = time.time() - start_time
            
            logger.info(f"索引构建完成: {len(vectors)}个向量, 耗时: {self.build_time:.2f}s")
            return True
            
        except Exception as e:
            logger.error(f"索引构建失败: {e}")
            return False
    
    def search(self, query_vector: np.ndarray, k: int = 10, 
              filter_func: Optional[callable] = None) -> SearchResult:
        """搜索最相似的向量"""
        if self.index is None:
            raise ValueError("索引未构建，请先调用build_index")
        
        start_time = time.time()
        
        query_vector = query_vector.astype('float32')
        if query_vector.ndim == 1:
            query_vector = query_vector.reshape(1, -1)
        
        # 执行搜索
        distances, indices = self.index.search(query_vector, k)
        
        # 处理结果
        valid_indices = []
        valid_distances = []
        valid_texts = []
        valid_metadata = []
        
        for dist, idx in zip(distances[0], indices[0]):
            if idx >= 0 and idx < len(self.texts):
                # 应用过滤函数
                if filter_func is None or filter_func(self.metadata[idx]):
                    valid_indices.append(idx)
                    valid_distances.append(float(dist))
                    valid_texts.append(self.texts[idx])
                    valid_metadata.append(self.metadata[idx])
        
        search_time = time.time() - start_time
        
        return SearchResult(
            indices=valid_indices,
            distances=valid_distances,
            texts=valid_texts,
            metadata=valid_metadata,
            search_time=search_time,
            total_results=len(valid_indices)
        )
    
    def batch_search(self, query_vectors: np.ndarray, k: int = 10) -> List[SearchResult]:
        """批量搜索"""
        if self.index is None:
            raise ValueError("索引未构建，请先调用build_index")
        
        start_time = time.time()
        
        query_vectors = query_vectors.astype('float32')
        distances, indices = self.index.search(query_vectors, k)
        
        results = []
        for i in range(len(query_vectors)):
            valid_indices = []
            valid_distances = []
            valid_texts = []
            valid_metadata = []
            
            for dist, idx in zip(distances[i], indices[i]):
                if idx >= 0 and idx < len(self.texts):
                    valid_indices.append(idx)
                    valid_distances.append(float(dist))
                    valid_texts.append(self.texts[idx])
                    valid_metadata.append(self.metadata[idx])
            
            results.append(SearchResult(
                indices=valid_indices,
                distances=valid_distances,
                texts=valid_texts,
                metadata=valid_metadata,
                search_time=(time.time() - start_time) / len(query_vectors),
                total_results=len(valid_indices)
            ))
        
        return results
    
    def add_vectors(self, embedding_result: EmbeddingResult, 
                   metadata: List[Dict] = None) -> bool:
        """增量添加向量到现有索引"""
        if self.index is None:
            logger.error("索引未构建，无法增量添加")
            return False
        
        vectors = embedding_result.embeddings.astype('float32')
        
        try:
            # 添加向量
            self.index.add(vectors)
            
            # 更新文本和元数据
            self.texts.extend(embedding_result.texts)
            new_metadata = metadata or [{'index': len(self.metadata) + i} 
                                      for i in range(len(embedding_result.texts))]
            self.metadata.extend(new_metadata)
            
            logger.info(f"成功添加 {len(vectors)} 个向量，当前总数: {len(self.texts)}")
            return True
            
        except Exception as e:
            logger.error(f"增量添加失败: {e}")
            return False
    
    def get_stats(self) -> IndexStats:
        """获取索引统计信息"""
        if self.index is None:
            return IndexStats(0, 0, self.index_type, 0, 0, 0)
        
        # 估算内存使用
        memory_usage = 0
        if hasattr(self.index, 'ntotal'):
            memory_usage = self.index.ntotal * self.dimension * 4 / (1024 * 1024)  # 假设float32
        
        return IndexStats(
            total_vectors=len(self.texts),
            dimension=self.dimension,
            index_type=self.index_type,
            build_time=self.build_time,
            memory_usage_mb=memory_usage,
            last_updated=time.time()
        )
    
    def save_index(self, save_name: str) -> bool:
        """保存索引到磁盘"""
        if self.index is None:
            logger.error("索引未构建，无法保存")
            return False
        
        try:
            save_dir = self.store_dir / save_name
            save_dir.mkdir(exist_ok=True)
            
            # 保存FAISS索引
            index_path = save_dir / "faiss_index.bin"
            faiss.write_index(self.index, str(index_path))
            
            # 保存文本和元数据
            data_path = save_dir / "store_data.pkl"
            store_data = {
                'texts': self.texts,
                'metadata': self.metadata,
                'dimension': self.dimension,
                'index_type': self.index_type,
                'build_time': self.build_time,
                'save_timestamp': time.time()
            }
            
            with open(data_path, 'wb') as f:
                pickle.dump(store_data, f)
            
            # 保存统计信息
            stats_path = save_dir / "stats.json"
            stats = self.get_stats()
            with open(stats_path, 'w', encoding='utf-8') as f:
                json.dump({
                    'total_vectors': stats.total_vectors,
                    'dimension': stats.dimension,
                    'index_type': stats.index_type,
                    'build_time': stats.build_time,
                    'memory_usage_mb': stats.memory_usage_mb,
                    'last_updated': stats.last_updated
                }, f, indent=2)
            
            logger.info(f"索引已保存: {save_dir}")
            return True
            
        except Exception as e:
            logger.error(f"索引保存失败: {e}")
            return False
    
    def load_index(self, load_name: str) -> bool:
        """从磁盘加载索引"""
        try:
            load_dir = self.store_dir / load_name
            
            if not load_dir.exists():
                logger.error(f"索引目录不存在: {load_dir}")
                return False
            
            # 加载FAISS索引
            index_path = load_dir / "faiss_index.bin"
            if not index_path.exists():
                logger.error(f"索引文件不存在: {index_path}")
                return False
            
            self.index = faiss.read_index(str(index_path))
            
            # 加载文本和元数据
            data_path = load_dir / "store_data.pkl"
            with open(data_path, 'rb') as f:
                store_data = pickle.load(f)
            
            self.texts = store_data['texts']
            self.metadata = store_data['metadata']
            self.dimension = store_data['dimension']
            self.index_type = store_data['index_type']
            self.build_time = store_data['build_time']
            
            logger.info(f"索引加载成功: {len(self.texts)}个向量, 维度: {self.dimension}")
            return True
            
        except Exception as e:
            logger.error(f"索引加载失败: {e}")
            return False


class MultiLevelVectorStore:
    """多层级向量存储，支持句子级和块级检索"""
    
    def __init__(self, dimension: int = 384):
        self.sentence_store = FAISSVectorStore(dimension, "flat")
        self.chunk_store = FAISSVectorStore(dimension, "ivf")
        self.dimension = dimension
        
    def build_from_hierarchical_embeddings(self, hierarchical_embeddings: Dict, 
                                         video_metadata: List[Dict] = None) -> bool:
        """从分层嵌入构建多级索引"""
        success = True
        
        # 构建句子级索引
        if 'sentence_level' in hierarchical_embeddings:
            sentence_result = hierarchical_embeddings['sentence_level']
            sentence_metadata = self._create_sentence_metadata(sentence_result, video_metadata)
            
            if not self.sentence_store.build_index(sentence_result, sentence_metadata):
                logger.error("句子级索引构建失败")
                success = False
        
        # 构建块级索引
        if 'chunk_level' in hierarchical_embeddings:
            chunk_result = hierarchical_embeddings['chunk_level']
            chunk_metadata = self._create_chunk_metadata(chunk_result, video_metadata)
            
            if not self.chunk_store.build_index(chunk_result, chunk_metadata):
                logger.error("块级索引构建失败")
                success = False
        
        return success
    
    def _create_sentence_metadata(self, sentence_result: EmbeddingResult, 
                                video_metadata: List[Dict] = None) -> List[Dict]:
        """为句子级嵌入创建元数据"""
        metadata = []
        for i, text in enumerate(sentence_result.texts):
            meta = {
                'type': 'sentence',
                'index': i,
                'text_length': len(text),
                'text_preview': text[:50] + '...' if len(text) > 50 else text
            }
            
            # 添加视频相关信息
            if video_metadata and i < len(video_metadata):
                meta.update(video_metadata[i])
            
            metadata.append(meta)
        
        return metadata
    
    def _create_chunk_metadata(self, chunk_result: EmbeddingResult, 
                              video_metadata: List[Dict] = None) -> List[Dict]:
        """为块级嵌入创建元数据"""
        metadata = []
        for i, text in enumerate(chunk_result.texts):
            meta = {
                'type': 'chunk',
                'index': i,
                'text_length': len(text),
                'text_preview': text[:100] + '...' if len(text) > 100 else text
            }
            
            # 添加块级信息
            if chunk_result.chunk_info and i < len(chunk_result.chunk_info):
                chunk_info = chunk_result.chunk_info[i]
                meta.update({
                    'sentence_count': chunk_info.get('sentence_count', 0),
                    'char_count': chunk_info.get('char_count', 0),
                    'start_sentence': chunk_info.get('start_sentence', 0),
                    'end_sentence': chunk_info.get('end_sentence', 0)
                })
            
            metadata.append(meta)
        
        return metadata
    
    def search_both_levels(self, query_vector: np.ndarray, k: int = 10) -> Dict[str, SearchResult]:
        """在两个级别同时搜索"""
        results = {}
        
        # 句子级搜索
        if self.sentence_store.index is not None:
            results['sentence_level'] = self.sentence_store.search(query_vector, k)
        
        # 块级搜索
        if self.chunk_store.index is not None:
            results['chunk_level'] = self.chunk_store.search(query_vector, k)
        
        return results
    
    def save_all(self, save_name: str) -> bool:
        """保存所有级别的索引"""
        success = True
        
        if not self.sentence_store.save_index(f"{save_name}_sentence"):
            success = False
        
        if not self.chunk_store.save_index(f"{save_name}_chunk"):
            success = False
        
        return success
    
    def load_all(self, load_name: str) -> bool:
        """加载所有级别的索引"""
        success = True
        
        if not self.sentence_store.load_index(f"{load_name}_sentence"):
            success = False
        
        if not self.chunk_store.load_index(f"{load_name}_chunk"):
            success = False
        
        return success


def main():
    """测试函数"""
    # 创建测试数据
    from .embeddings import EmbeddingManager
    
    embedding_manager = EmbeddingManager()
    test_text = "这是一个测试文本，用于验证向量存储功能。我们需要确保检索性能达到要求。"
    
    # 创建嵌入
    hierarchical_embeddings = embedding_manager.create_hierarchical_embeddings(test_text)
    
    # 测试多级向量存储
    vector_store = MultiLevelVectorStore()
    
    if vector_store.build_from_hierarchical_embeddings(hierarchical_embeddings):
        print("多级索引构建成功")
        
        # 测试搜索
        test_query = embedding_manager.encode_texts(["测试查询文本"])[0]
        results = vector_store.search_both_levels(test_query, k=3)
        
        for level, result in results.items():
            print(f"{level} 搜索结果: {result.total_results}个, 用时: {result.search_time:.3f}s")
    else:
        print("索引构建失败")


if __name__ == "__main__":
    main()