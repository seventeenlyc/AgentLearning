from langgraph.graph import MessagesState


class State(MessagesState):
    # messages 保留完整原文；summary 只用于构造发送给模型的上下文。
    summary: str
    summarized_until: int  # 已总结到的消息位置，不包含这个位置
