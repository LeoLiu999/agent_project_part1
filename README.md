# Week 1 — 工程化 LLM 调用 Demo

## 项目结构

```
week1_agent_project/
├── main.py                 # CLI 入口（chat / json / stream 三个子命令）
├── src/
│   ├── llm_client.py       # LLMClient 核心封装
│   └── utils.py            # 公共工具函数
├── tests/
│   └── test_llm_client.py  # 单元测试（mock，不消耗 Token）
├── .env.example            # 环境变量模板
└── pyproject.toml          # 依赖管理
```

## 快速开始

```bash
# 1. 安装依赖（推荐 uv / pdm，也可以用 pip）
pip install -e ".[dev]"

# 2. 配置 API Key
cp .env.example .env
# 编辑 .env 填入真实 OPENAI_API_KEY

# 3. 运行
python main.py chat     # 交互式聊天
python main.py json     # 结构化输出（NL → SQL）
python main.py stream   # 流式输出
```

## 运行测试

```bash
pytest -v
pytest --cov=src  # 带覆盖率
```

## 设计要点

| 决策 | 理由 |
|------|------|
| 封装 LLMClient 类 | 统一入口，后续加重试/限流/日志只需改一处 |
| 静态方法构建消息 | 消息格式集中管理，避免散落各处的 dict 字面量 |
| call / call_stream / call_json 三方法 | 按场景拆分，调用方代码简洁 |
| 单测 mock OpenAI SDK | 不消耗 Token，CI 可跑 |
| pyproject.toml | 现代 Python 依赖管理，替代 requirements.txt |