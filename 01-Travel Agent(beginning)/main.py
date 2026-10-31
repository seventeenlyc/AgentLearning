import os
import re
import sys
from pathlib import Path
from dotenv import load_dotenv

# 1. 优先加载当前目录或上层目录的 .env 配置文件
current_dir = Path(__file__).resolve().parent
env_candidates = [
    current_dir / ".env",
    current_dir.parent / ".env",
    current_dir.parent / "02-智能体经典范式构建" / ".env"
]
for p in env_candidates:
    if p.exists():
        load_dotenv(p)
        break

if str(current_dir) not in sys.path:
    sys.path.insert(0, str(current_dir))

import tool
from llm import LLMClient

# 2. 读取 ASTRAFLOW 配置（若未配置则回退到备用配置）
LLM_API_KEY = os.environ.get("ASTRAFLOW_API_KEY") or os.environ.get("LOCAL_KEY", "ollama")
LLM_MODEL = os.environ.get("ASTRAFLOW_MODEL") or os.environ.get("LOCAL_MODEL", "deepseek-v4.1-flash")
BASE_URL = os.environ.get("ASTRAFLOW_BASE_URL") or os.environ.get("LOCAL_URL", "https://api.modelverse.cn/v1")

llm = LLMClient(LLM_MODEL, BASE_URL, LLM_API_KEY)

SYSTEM_PROMPT = """你是一个智能旅行助手。你的任务是分析用户的请求，并使用可用工具一步步地解决问题。

# 可用工具:
- `get_weather(city: str)`: 查询指定城市的实时天气。
- `get_attraction(city: str, weather: str)`: 根据城市和天气搜索推荐的旅游景点。

# 输出格式要求:
你的每次回复必须严格遵循以下格式，包含一对Thought和Action，不可输出其他内容：

Thought: [你的思考过程和下一步计划]
Action: [你要执行的具体行动]

Action的格式必须是以下之一：
1. 调用工具：function_name(arg_name="arg_value")
2. 结束任务：Finish[最终答案]

# 重要提示:
- 每次只输出一对Thought-Action
- Action必须在同一行，不要换行
- 当收集到足够信息可以回答用户问题时，必须使用 Action: Finish[最终答案] 格式结束

请开始吧！"""


def run_travel_agent(user_prompt: str, max_turns: int = 10):
    print("=" * 60)
    print(f"用户问题: {user_prompt}")
    print("=" * 60)

    prompt_history = [f"用户请求:{user_prompt}"]

    for i in range(max_turns):
        print(f"\n--- 第 {i + 1} 轮推理 ---")
        full_prompt = "\n".join(prompt_history)
        llm_output = llm.generate(full_prompt, SYSTEM_PROMPT)
        print(f"Agent 输出:\n{llm_output}")

        # 匹配 Action
        action_match = re.search(r"Action\s*:\s*(.*)", llm_output, re.DOTALL)
        if not action_match:
            tips = "警告！未能解析到 Action 字段。请确保你的回复严格遵循 'Thought: ... Action: ...' 的格式。"
            print(tips)
            prompt_history.append(f"Observation: {tips}")
            continue

        action_str = action_match.group(1).strip()

        # 处理 Finish
        if "Finish" in action_str:
            finish_match = re.search(r"Finish\s*\[(.*)\]", action_str, re.DOTALL)
            if finish_match:
                final_answer = finish_match.group(1).strip()
            else:
                final_answer = re.sub(r"^Finish\s*[:\[]?", "", action_str).rstrip("] \n*")
            print("\n" + "=" * 60)
            print("【任务完成】最终推荐结果：")
            print(final_answer)
            print("=" * 60)
            return final_answer

        # 解析工具调用
        tool_match = re.search(r"(\w+)\s*\((.*)\)", action_str, re.DOTALL)
        if not tool_match:
            tips = f"错误: 无法解析行动格式 '{action_str}'。请按 'function_name(arg_name=\"arg_value\")' 格式调用工具。"
            print(tips)
            prompt_history.append(f"Observation: {tips}")
            continue

        tool_name = tool_match.group(1)
        args_str = tool_match.group(2)
        # 同时匹配单双引号与参数
        kwargs = dict(re.findall(r'(\w+)\s*=\s*["\']([^"\']*)["\']', args_str))

        if tool_name in tool.available_tools:
            try:
                observation = tool.available_tools[tool_name](**kwargs)
            except Exception as e:
                observation = f"错误: 执行工具 '{tool_name}' 失败: {e}"
        else:
            observation = f"错误: 未定义的工具 '{tool_name}'"

        observation_str = f"Observation: {observation}"
        print(f"\n工具返回结果: {observation}")
        prompt_history.append(f"Thought-Action: {llm_output}")
        prompt_history.append(observation_str)

    print("已达到最大轮询次数，未完成任务。")
    return None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
    else:
        query = input("输入你的问题: \n").strip()
        if not query:
            query = "我想去北京旅游，今天天气怎么样？有什么推荐？"
    run_travel_agent(query)
