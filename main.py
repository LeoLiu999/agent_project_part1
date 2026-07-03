"""
AI Agent Week 1 — 工程化 LLM 调用 Demo
用法：
    python main.py chat        # 交互式聊天
    python main.py json        # 结构化输出示例
    python main.py stream      # 流式输出示例
"""
import sys
import os
from dotenv import load_dotenv

load_dotenv()

from src.llm_client import LLMClient

def cmd_chat():
    """交互式多轮聊天"""
    client = LLMClient()
    messages = client.build_messages(
        system_prompt="你是一个资深后端工程师，请你用简洁专业的语言回答问题。"
    )
    
    print("🤖 LLM Chat 已启动（输入 exit 退出）\n")
    
    while True:
        user_input = input("用户：").strip()
        if not user_input or user_input.lower() == "exit":
            print("已退出 LLM Chat")
            break
        
        messages.append(client.user_message(user_input))
        reply = client.call(messages)
        print("LLM：", reply)
        messages.append(client.assistant_message(reply))
        
    
def cmd_stream():
    """流式输出示例"""      
    client = LLMClient()
    messages = client.build_messages(
        system_prompt="你是一个智能助手，请你用简洁专业的语言回答问题。",
    )
    
    print("🤖 LLM Chat 已启动（输入 exit 退出）\n")
    
    while True:
        user_input = input("用户：").strip()
        if not user_input or user_input.lower() == "exit":
            print("已退出 LLM Chat")
            break
        
        messages.append(client.user_message(user_input))

        print("LLM：", end="", flush=True)
        reply = ""
        for chunk in client.call_stream(messages):
            reply += chunk
            print(chunk, end="", flush=True)
        print()
        messages.append(client.assistant_message(reply))
    

def cmd_json():
    """结构化输出示例"""      
    client = LLMClient()
    result = client.extract_sql("查询最近7天注册的用户数量，用户表为user，注册时间字段为created_at，主键为user_id")
    import json
    print(json.dumps(result, indent=2, ensure_ascii=False))

if __name__ == "__main__":
    commands = {
        "chat": cmd_chat,
        "stream": cmd_stream,
        "json": cmd_json,
    }
    cmd = sys.argv[1] if len(sys.argv) > 1 else "chat"
    if cmd in commands:
        commands[cmd]()
    else:
        print(f"未知命令：{cmd}")
    
    