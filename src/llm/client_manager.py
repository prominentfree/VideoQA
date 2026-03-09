"""
大语言模型客户端管理器
支持多种LLM API的统一调用和负载均衡
"""
import asyncio
import time
import json
import hashlib
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union, Any
from dataclasses import dataclass, asdict
from pathlib import Path
import logging
import random

import openai
from openai import AsyncOpenAI
import httpx

from config import get_config

config = get_config()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class LLMRequest:
    """LLM请求数据结构"""
    messages: List[Dict[str, str]]
    model: str = "Qwen/Qwen2.5-72B-Instruct"
    temperature: float = 0.7
    max_tokens: int = 1000
    stream: bool = False
    user_id: str = "default"


@dataclass
class LLMResponse:
    """LLM响应数据结构"""
    content: str
    model: str
    usage: Dict[str, int]
    finish_reason: str
    response_time: float
    cached: bool = False
    confidence_score: float = 0.0


@dataclass
class APIConfig:
    """API配置数据结构"""
    name: str
    api_key: str
    base_url: str
    models: List[str]
    max_requests_per_minute: int = 60
    timeout: int = 30
    enabled: bool = True


class LLMClient(ABC):
    """LLM客户端抽象基类"""
    
    def __init__(self, config: APIConfig):
        self.config = config
        self.request_count = 0
        self.last_reset_time = time.time()
        
    @abstractmethod
    async def generate_response(self, request: LLMRequest) -> LLMResponse:
        """生成响应"""
        pass
    
    def can_handle_request(self) -> bool:
        """检查是否可以处理请求"""
        current_time = time.time()
        
        # 重置计数器（每分钟）
        if current_time - self.last_reset_time >= 60:
            self.request_count = 0
            self.last_reset_time = current_time
        
        return (self.config.enabled and 
                self.request_count < self.config.max_requests_per_minute)
    
    def increment_request_count(self):
        """增加请求计数"""
        self.request_count += 1


class OpenAIClient(LLMClient):
    """OpenAI客户端实现"""
    
    def __init__(self, config: APIConfig):
        super().__init__(config)
        self.client = AsyncOpenAI(
            api_key=config.api_key,
            base_url=config.base_url,
            timeout=config.timeout
        )
    
    async def generate_response(self, request: LLMRequest) -> LLMResponse:
        """生成OpenAI响应"""
        start_time = time.time()
        
        try:
            response = await self.client.chat.completions.create(
                model=request.model,
                messages=request.messages,
                temperature=request.temperature,
                max_tokens=request.max_tokens,
                stream=request.stream
            )
            
            self.increment_request_count()
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=response.choices[0].message.content,
                model=response.model,
                usage=response.usage.model_dump() if response.usage else {},
                finish_reason=response.choices[0].finish_reason,
                response_time=response_time
            )
            
        except Exception as e:
            logger.error(f"OpenAI API调用失败: {e}")
            raise


class OllamaClient(LLMClient):
    """Ollama本地客户端实现"""
    
    def __init__(self, config: APIConfig):
        super().__init__(config)
        self.client = httpx.AsyncClient(timeout=config.timeout)
    
    async def generate_response(self, request: LLMRequest) -> LLMResponse:
        """生成Ollama响应"""
        start_time = time.time()
        
        try:
            # 转换消息格式
            prompt = self._convert_messages_to_prompt(request.messages)
            
            payload = {
                "model": request.model,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": request.temperature,
                    "num_predict": request.max_tokens
                }
            }
            
            response = await self.client.post(
                f"{self.config.base_url}/api/generate",
                json=payload
            )
            response.raise_for_status()
            
            result = response.json()
            self.increment_request_count()
            response_time = time.time() - start_time
            
            return LLMResponse(
                content=result.get("response", ""),
                model=request.model,
                usage={"total_tokens": len(result.get("response", "").split())},
                finish_reason="stop",
                response_time=response_time
            )
            
        except Exception as e:
            logger.error(f"Ollama API调用失败: {e}")
            raise
    
    def _convert_messages_to_prompt(self, messages: List[Dict[str, str]]) -> str:
        """将消息转换为prompt格式"""
        prompt_parts = []
        for msg in messages:
            role = msg["role"]
            content = msg["content"]
            
            if role == "system":
                prompt_parts.append(f"System: {content}")
            elif role == "user":
                prompt_parts.append(f"Human: {content}")
            elif role == "assistant":
                prompt_parts.append(f"Assistant: {content}")
        
        prompt_parts.append("Assistant:")
        return "\n".join(prompt_parts)


class ResponseCache:
    """响应缓存管理器"""
    
    def __init__(self, cache_dir: str = None, max_size: int = 1000):
        self.cache_dir = Path(cache_dir or config.DATA_DIR) / "llm_cache"
        self.cache_dir.mkdir(exist_ok=True)
        self.max_size = max_size
        self.memory_cache = {}
        
    def get_cache_key(self, request: LLMRequest) -> str:
        """生成缓存键"""
        # 使用消息内容、模型和关键参数生成hash
        cache_content = {
            "messages": request.messages,
            "model": request.model,
            "temperature": round(request.temperature, 2),
            "max_tokens": request.max_tokens
        }
        
        content_str = json.dumps(cache_content, sort_keys=True)
        return hashlib.md5(content_str.encode()).hexdigest()
    
    async def get(self, request: LLMRequest) -> Optional[LLMResponse]:
        """获取缓存响应"""
        cache_key = self.get_cache_key(request)
        
        # 首先检查内存缓存
        if cache_key in self.memory_cache:
            response = self.memory_cache[cache_key]
            response.cached = True
            return response
        
        # 检查磁盘缓存
        cache_file = self.cache_dir / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    response = LLMResponse(**data)
                    response.cached = True
                    
                    # 加入内存缓存
                    self.memory_cache[cache_key] = response
                    return response
            except Exception as e:
                logger.warning(f"缓存文件读取失败: {e}")
        
        return None
    
    async def set(self, request: LLMRequest, response: LLMResponse):
        """设置缓存响应"""
        cache_key = self.get_cache_key(request)
        
        # 存储到内存缓存
        if len(self.memory_cache) >= self.max_size:
            # 随机删除一些旧项
            keys_to_remove = random.sample(list(self.memory_cache.keys()), 
                                         self.max_size // 4)
            for key in keys_to_remove:
                del self.memory_cache[key]
        
        self.memory_cache[cache_key] = response
        
        # 存储到磁盘缓存
        cache_file = self.cache_dir / f"{cache_key}.json"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(asdict(response), f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.warning(f"缓存文件写入失败: {e}")


class LLMClientManager:
    """LLM客户端管理器主类"""
    
    def __init__(self):
        self.clients: Dict[str, LLMClient] = {}
        self.cache = ResponseCache()
        self.load_client_configs()
        
    def load_client_configs(self):
        """加载客户端配置"""
        # 默认配置
        default_configs = [
            APIConfig(
                name="openai",
                api_key=config.OPENAI_API_KEY if hasattr(config, 'OPENAI_API_KEY') else "",
                base_url=getattr(config, 'OPENAI_BASE_URL', ''),
                models=getattr(config, 'SUPPORTED_MODELS', ["gpt-4"]),
                max_requests_per_minute=60,
                enabled=bool(getattr(config, 'OPENAI_API_KEY', ''))
            ),
            APIConfig(
                name="ollama",
                api_key="",
                base_url="http://localhost:11434",
                models=["llama2", "mistral", "codellama"],
                max_requests_per_minute=120,
                enabled=False  # 默认禁用，避免连接错误
            )
        ]
        
        # # 尝试从配置文件加载更多配置
        # config_file = Path(config.DATA_DIR) / "llm_configs.json"
        # if config_file.exists():
        #     try:
        #         with open(config_file, 'r', encoding='utf-8') as f:
        #             custom_configs = json.load(f)
        #             for cfg in custom_configs:
        #                 default_configs.append(APIConfig(**cfg))
        #     except Exception as e:
        #         logger.warning(f"自定义LLM配置加载失败: {e}")
        
        # 初始化客户端
        for api_config in default_configs:
            if not api_config.enabled:
                print("未找到配置")
                continue
            print("找到配置，并且配置正确！")    
            try:
                if api_config.name == "openai":
                    client = OpenAIClient(api_config)
                elif api_config.name == "ollama":
                    client = OllamaClient(api_config)
                else:
                    logger.warning(f"未知的LLM客户端类型: {api_config.name}")
                    continue
                
                self.clients[api_config.name] = client
                logger.info(f"LLM客户端已加载: {api_config.name}")
                
            except Exception as e:
                logger.error(f"LLM客户端初始化失败 {api_config.name}: {e}")
    
    def get_available_clients(self, model: str = None) -> List[str]:
        """获取可用的客户端列表"""
        available = []
        
        for name, client in self.clients.items():
            if client.can_handle_request():
                if model is None or model in client.config.models:
                    available.append(name)
        
        return available
    
    def select_best_client(self, model: str = None) -> Optional[str]:
        """选择最佳客户端"""
        available_clients = self.get_available_clients(model)
        
        logger.info(f"正在为模型 '{model}' 选择客户端")
        logger.info(f"可用客户端: {available_clients}")
        
        if not available_clients:
            logger.error(f"没有可用的客户端可以处理模型: {model}")
            # 输出每个客户端的详细信息用于调试
            for name, client in self.clients.items():
                model_match = model is None or model in client.config.models
                logger.error(f"客户端 {name}: enabled={client.config.enabled}, "
                           f"can_handle={client.can_handle_request()}, "
                           f"model_match={model_match}, "
                           f"models={client.config.models}")
            return None
        
        # 简单的负载均衡策略：选择请求数最少的客户端
        best_client = min(available_clients, 
                         key=lambda name: self.clients[name].request_count)
        
        logger.info(f"选择客户端: {best_client}")
        return best_client
    
    async def generate_response(self, request: LLMRequest, 
                              preferred_client: str = None) -> LLMResponse:
        """生成响应"""
        # 首先检查缓存
        cached_response = await self.cache.get(request)
        if cached_response:
            logger.info(f"使用缓存响应: {request.model}")
            return cached_response
        
        # 选择客户端
        if preferred_client and preferred_client in self.clients:
            client_name = preferred_client
        else:
            client_name = self.select_best_client(request.model)
        
        if not client_name:
            raise ValueError("没有可用的LLM客户端")
        
        client = self.clients[client_name]
        
        try:
            # 生成响应
            response = await client.generate_response(request)
            
            # 缓存响应
            await self.cache.set(request, response)
            
            logger.info(f"LLM响应生成完成: {client_name}/{request.model}, "
                       f"用时: {response.response_time:.2f}s")
            
            return response
            
        except Exception as e:
            logger.error(f"LLM响应生成失败 {client_name}: {e}")
            
            # 尝试其他客户端
            available_clients = self.get_available_clients(request.model)
            if client_name in available_clients:
                available_clients.remove(client_name)
            
            if available_clients:
                logger.info(f"尝试备用客户端: {available_clients[0]}")
                backup_client = self.clients[available_clients[0]]
                response = await backup_client.generate_response(request)
                await self.cache.set(request, response)
                return response
            
            raise
    
    async def batch_generate(self, requests: List[LLMRequest]) -> List[LLMResponse]:
        """批量生成响应"""
        tasks = []
        for request in requests:
            task = asyncio.create_task(self.generate_response(request))
            tasks.append(task)
        
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        
        # 处理异常
        valid_responses = []
        for i, response in enumerate(responses):
            if isinstance(response, Exception):
                logger.error(f"批量请求 {i} 失败: {response}")
                # 创建错误响应
                error_response = LLMResponse(
                    content="抱歉，生成响应时出现错误。",
                    model=requests[i].model,
                    usage={},
                    finish_reason="error",
                    response_time=0.0
                )
                valid_responses.append(error_response)
            else:
                valid_responses.append(response)
        
        return valid_responses
    
    def get_client_stats(self) -> Dict[str, Dict]:
        """获取客户端统计信息"""
        stats = {}
        for name, client in self.clients.items():
            stats[name] = {
                "enabled": client.config.enabled,
                "request_count": client.request_count,
                "max_requests": client.config.max_requests_per_minute,
                "models": client.config.models,
                "can_handle": client.can_handle_request()
            }
        return stats


async def main():
    """测试函数"""
    manager = LLMClientManager()
    
    # 测试请求
    request = LLMRequest(
        messages=[
            {"role": "system", "content": "你是一个有用的AI助手。"},
            {"role": "user", "content": "什么是人工智能？"}
        ],
        model="gpt-3.5-turbo",
        temperature=0.7,
        max_tokens=500
    )
    
    try:
        response = await manager.generate_response(request)
        print(f"响应: {response.content}")
        print(f"模型: {response.model}")
        print(f"用时: {response.response_time:.2f}s")
        print(f"缓存: {response.cached}")
    except Exception as e:
        print(f"测试失败: {e}")
    
    # 客户端统计
    stats = manager.get_client_stats()
    print(f"客户端统计: {stats}")


if __name__ == "__main__":
    asyncio.run(main())