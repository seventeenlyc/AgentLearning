from Memory import *
from Reflection import ReflectionAgent
from Planner import *
from ReActAgent import ReActAgent
from HelloAgentLLM import HelloAgentLLM
from tools import *
if __name__ == '__main__':
    question="请比较 GPT-5.6Sol、Claude Opus 4.8 和 Gemini 3.8 flash 在 2026 年 9 月的最新能力、API 价格、上下文窗口和编程表现，并结合“学生个人开发者，主要用于 Agent 开发和代码调试，每月预算 100 元人民币以内”的条件，给出最适合我的选择。要求优先查官方资料；如果官方没有编程能力对比，再查可信的第三方评测。"
    llm = HelloAgentLLM()
    planer=Planner(llm)
    state=AgentState()
    ref=ReflectionAgent(llm)
    plan=planer.planer(question)
    state.plan=plan
    state.task_id="001"
    res=planer.solve(state,question,plan)
    reflection=ref.reflect(res)
    print("*"*400)
    print(res)
    print("*"*400)
    print(reflection)