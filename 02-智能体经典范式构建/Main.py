from Memory import *
from Reflection import ReflectionAgent
from Planner import *
from ReActAgent import ReActAgent
from HelloAgentLLM import HelloAgentLLM
from tools import *
if __name__ == '__main__':
    question="请你比较Gemini4Argon、Carbon、Hydrogen、Neon四款模型的各自侧重点与性能，给出使用的建议"
    llm = HelloAgentLLM()
    planer=Planner(llm)
    state=AgentState()
    ref=ReflectionAgent(llm)
    plan=planer.planer(question)
    state.plan=plan
    state.task_id="001"
    res=planer.solve(state,question,plan)
    reflection=ref.reflect(state)
    print("*"*400)
    print(res)
    print("*"*400)
    print(reflection)