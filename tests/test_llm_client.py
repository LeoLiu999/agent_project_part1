"""
LLMClient 单元测试
使用 pytest + unittest.mock  mock OpenAI SDK，不消耗真实 Token
"""
import json
import pytest
from unittest.mock import MagicMock, patch

from src.llm_client import LLMClient


# ── Fixture ──

@pytest.fixture
def client():
    """创建一个 LLMClient 实例（不依赖真实 API Key）"""
    with patch.dict("os.environ", {"OPENAI_API_KEY": "test-key", "OPENAI_BASE_URL": "https://test.com"}):
        c = LLMClient(model="gpt-4o-mini", temperature=0.5)
    c._client = MagicMock()  # mock 掉 OpenAI client
    return c


# ── 消息构造测试 ──

class TestMessageBuilders:
    def test_system_message(self):
        msg = LLMClient.system_message("你是一个助手")
        assert msg == {"role": "system", "content": "你是一个助手"}

    def test_user_message(self):
        msg = LLMClient.user_message("你好")
        assert msg == {"role": "user", "content": "你好"}

    def test_assistant_message(self):
        msg = LLMClient.assistant_message("你好，有什么可以帮你？")
        assert msg == {"role": "assistant", "content": "你好，有什么可以帮你？"}

    def test_build_messages_with_user_prompt(self, client):
        msgs = client.build_messages("系统指令", "用户问题")
        assert len(msgs) == 2
        assert msgs[0]["role"] == "system"
        assert msgs[1]["role"] == "user"

    def test_build_messages_without_user_prompt(self, client):
        msgs = client.build_messages("系统指令")
        assert len(msgs) == 1


# ── 参数构建测试 ──

class TestBuildParams:
    def test_default_params(self, client):
        messages = [{"role": "user", "content": "test"}]
        params = client._build_params(messages)
        assert params["model"] == "gpt-4o-mini"
        assert params["temperature"] == 0.5
        assert params["max_tokens"] == 2048
        assert "response_format" not in params

    def test_override_temperature(self, client):
        messages = [{"role": "user", "content": "test"}]
        params = client._build_params(messages, temperature=0.0)
        assert params["temperature"] == 0.0

    def test_response_format(self, client):
        messages = [{"role": "user", "content": "test"}]
        params = client._build_params(messages, response_format={"type": "json_object"})
        assert params["response_format"] == {"type": "json_object"}


# ── call / call_json 测试 ──

class TestCall:
    def test_call_returns_text(self, client):
        # mock response
        mock_choice = MagicMock()
        mock_choice.message.content = "Hello, World!"
        client._client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

        messages = [{"role": "user", "content": "hi"}]
        result = client.call(messages)
        assert result == "Hello, World!"

    def test_call_json_parses_dict(self, client):
        json_str = json.dumps({"sql": "SELECT 1", "explanation": "test"})
        mock_choice = MagicMock()
        mock_choice.message.content = json_str
        client._client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

        messages = [{"role": "user", "content": "query"}]
        result = client.call_json(messages)
        assert isinstance(result, dict)
        assert result["sql"] == "SELECT 1"


# ── extract_sql 测试 ──

class TestExtractSQL:
    def test_extract_sql_structure(self, client):
        json_str = json.dumps({"sql": "SELECT COUNT(*) FROM users WHERE created_at >= NOW() - INTERVAL 7 DAY", "explanation": "统计近 7 天注册用户"})
        mock_choice = MagicMock()
        mock_choice.message.content = json_str
        client._client.chat.completions.create.return_value = MagicMock(choices=[mock_choice])

        result = client.extract_sql("查询最近 7 天注册的用户数量")
        assert "sql" in result
        assert "explanation" in result


# ── 流式调用测试 ──

class TestCallStream:
    def test_stream_yields_chunks(self, client):
        # 模拟 3 个 chunk
        chunks = [
            MagicMock(choices=[MagicMock(delta=MagicMock(content="Hello"))]),
            MagicMock(choices=[MagicMock(delta=MagicMock(content=" World"))]),
            MagicMock(choices=[MagicMock(delta=MagicMock(content="!"))]),
        ]
        client._client.chat.completions.create.return_value = chunks

        messages = [{"role": "user", "content": "hi"}]
        result = list(client.call_stream(messages))
        assert result == ["Hello", " World", "!"]