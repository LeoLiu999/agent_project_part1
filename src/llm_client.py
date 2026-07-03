"""
LLMClient — 对 OpenAI SDK 的工程化封装
支持：普通调用 / 流式调用 / JSON 模式 / 多轮对话
"""

import os
import json
from typing import Any, Dict, List, Iterator

from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

_DEFAULT_MODEL = os.getenv("DEFAULT_MODEL")
_DEFAULT_TEMPERATURE = 0.7
_DEFAULT_MAX_TOKENS = 2048

class LLMClient:
    """统一的 LLM 调用入口，方便后续扩展（重试、限流、日志、Mock）"""

    
    def __init__(        # 初始化方法，用于创建类的实例
        self,            
        model : str = _DEFAULT_MODEL,    
        temperature : float = _DEFAULT_TEMPERATURE,
        max_tokens : int = _DEFAULT_MAX_TOKENS,
    ):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        self._client = OpenAI(    # 创建OpenAI客户端实例
            api_key=os.getenv("OPENAI_API_KEY"),   
            base_url=os.getenv("OPENAI_API_BASE_URL"),   
        )
        
        
    def build_messages(self, system_prompt :str, user_prompt :str | None = None ) -> List[Dict[str, str]]:
        """根据 system prompt 构建消息列表"""
        
        messages = [self.system_message(system_prompt)]
        if user_prompt:
            messages.append( self.user_message(user_prompt) )
        
        return messages
    
    @staticmethod
    def system_message(content : str) -> Dict[str, str]:
        """构建 system message"""

        return {
            "role": "system",
            "content": content,
        }
    
    @staticmethod
    def user_message(content : str) -> Dict[str, str]:
        """构建 user message"""

        return {
            "role": "user",
            "content": content,
        }
    
    
    @staticmethod
    def assistant_message(content : str) -> Dict[str, str]:
        """构建 assistant message"""

        return {
            "role": "assistant",
            "content": content,
        }    
    
    def call(
        self,
        messages : List[Dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: Dict[str, str] | None = None,
    ) -> str:
        """
        普通（非流式）调用，返回纯文本 reply
        """
        params = self._build_params(
            messages,
            temperature,
            max_tokens,
            response_format,
        )
        
        response = self._client.chat.completions.create(
            **params
        )
        return response.choices[0].message.content

    def call_stream(
        self,
        messages: List[Dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None
    ) -> Iterator[str]:
        """
        流式调用，返回生成器
        """
        params = self._build_params(
            messages,
            temperature,
            max_tokens
        )
        params['stream'] = True
        stream = self._client.chat.completions.create(**params)
        for chunk in stream:
            content = chunk.choices[0].delta.content
            if content:
                yield content

    def call_json(
        self,
        messages:List[Dict[str, str]],
        temperature: float |None = None,
        max_tokens : int | None = None
    ) -> Dict[str, Any]:
        """
            强制JSON输出，返回解析后的Dict
        """
        response_format = {
            "type" : "json_object"
        }
        response = self.call(
            messages,
            temperature,
            max_tokens,
            response_format
        ) 
        return json.loads(response)
    
    def extract_sql(
        self,
        user_query : str
    ) -> Dict[str, str]:
        """
            将用户的自然语言查询转换为SQL查询
        """
        system_prompt = """
            你是一个Sql专家，请将用户的自然语言查询转换为SQL查询，你需要输出JSON：
            {
                "sql":"生成的sql",
                "explanation" : "sql的作用说明"
            }
            请确保生成的SQL查询语法正确，并且能够在数据库中执行。
            只输出JSON，不要包含任何解释或额外信息。
        """
        messages = self.build_messages(system_prompt, user_query)
        return self.call_json(messages, temperature = 0)
    
    # -------- 内部方法 ---------

    def _build_params(
        self,
        messages: List[Dict[str, str]],
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: Dict[str, str] | None = None,
    ) -> Dict[str, Any]:
        """构建请求参数"""
        
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature if temperature is not None else self.temperature,
            "max_tokens": max_tokens if max_tokens is not None else self.max_tokens,
        }
        
        if response_format:
            params["response_format"] = response_format
            
        return params    
     
     