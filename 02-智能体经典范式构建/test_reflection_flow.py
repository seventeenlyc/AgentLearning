import unittest
from unittest.mock import patch

from Memory import AgentState
from ReActAgent import ReActAgent
from tools.Tools import ToolExecutor


class FakeCompacter:
    def compact_message(self, observation, question):
        return observation


class FakeLLM:
    def __init__(self, action, follow_up_action=None):
        self.action = action
        self.follow_up_action = follow_up_action
        self.calls = 0

    def generate(self, messages, temperature=0, output=True):
        self.calls += 1
        if self.calls == 1:
            return f"```python\n{self.action}\n```"
        if self.calls == 3 and self.follow_up_action is not None:
            return f"```python\n{self.follow_up_action}\n```"
        return (
            "```python\n"
            "{'status': 'pass', 'assessment': '已检查', 'issues': [], "
            "'missing_information': [], 'corrections': [], "
            "'next_actions': [], 'should_replan': False}\n"
            "```"
        )


class ReflectionFlowTests(unittest.TestCase):
    def test_tool_error_reaches_reflection(self):
        llm = FakeLLM(
            "{'Thought': '调用工具', 'Action': "
            "{'tool_name': 'search', 'tool_input': {'query': 'test'}}}",
            "{'Thought': '结束任务', 'Action': "
            "{'tool_name': 'Finish', 'tool_input': "
            "{'status': 'success', 'answer': '完成'}}}",
        )

        with patch('ReActAgent.Compacter', FakeCompacter):
            agent = ReActAgent(llm, ToolExecutor(), max_step=2)

        agent.tool.tools['search']['func'] = lambda tool_input: (
            ['forced error'],
            'forced error',
        )
        state = AgentState(task_id='test-tool-error', task='测试工具错误')

        agent.run('触发工具错误', state=state)

        self.assertEqual(state.reflection['status'], 'pass')

    def test_finish_reaches_reflection(self):
        llm = FakeLLM(
            "{'Thought': '结束任务', 'Action': "
            "{'tool_name': 'Finish', 'tool_input': "
            "{'status': 'success', 'answer': '完成'}}}"
        )
        with patch('ReActAgent.Compacter', FakeCompacter):
            agent = ReActAgent(llm, ToolExecutor(), max_step=1)

        state = AgentState(task_id='test-finish', task='测试正常结束')

        agent.run('正常结束', state=state)

        self.assertEqual(state.reflection['status'], 'pass')


if __name__ == '__main__':
    unittest.main()
