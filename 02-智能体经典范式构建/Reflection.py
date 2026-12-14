import ast
import json
import re
from typing import Any, Dict, List

from HelloAgentLLM import HelloAgentLLM
from Prompt import REFLECTION_PROMPT_TEMPLATE
from Memory import AgentState


class ReflectionAgent:
    """读取 AgentState，并生成结构化的执行质量评估。"""

    _VALID_STATUSES = {"pass", "needs_revision", "failed"}

    def __init__(self, llm: Any) -> None:
        self.llm = llm

    def reflect(self, state: AgentState, temperature: float = 0.1) -> Dict[str, Any]:
        if not isinstance(state, AgentState):
            raise TypeError("state 必须是 AgentState")

        print("[Reflection] start")
        print("reflect已触发")
        context = json.dumps(
            state.get_reflection_context(),
            ensure_ascii=False,
            indent=2,
            default=str,
        )
        messages = [
            {
                "role": "user",
                "content": REFLECTION_PROMPT_TEMPLATE.format(context=context),
            }
        ]

        response = self.llm.generate(messages, temperature) or ""
        result = self._parse_response(response)
        state.reflection = result
        print(f"[Reflection] done: {result.get('status', 'unknown')}")
        return result

    @classmethod
    def _parse_response(cls, response: str) -> Dict[str, Any]:
        """
        解析 LLM 的输出，提取结构化的 Reflection 结果。
        """
        candidate = cls._extract_dict_text(response)
        if not candidate:
            return cls._failure("Reflection 没有返回字典")

        payload = None
        parse_errors: List[str] = []
        for parser in (ast.literal_eval, json.loads):
            try:
                payload = parser(candidate)
                break
            except (ValueError, SyntaxError, json.JSONDecodeError) as exc:
                parse_errors.append(str(exc))

        if not isinstance(payload, dict):
            return cls._failure("Reflection 返回内容不是字典")

        issues = cls._as_list(payload.get("issues"))
        status = payload.get("status", "needs_revision")
        if status not in cls._VALID_STATUSES:
            issues.append(f"未知的 Reflection status: {status}")
            status = "needs_revision"

        return {
            "status": status,
            "assessment": str(payload.get("assessment", "")),
            "issues": issues,
            "missing_information": cls._as_list(
                payload.get("missing_information")
            ),
            "corrections": cls._as_list(payload.get("corrections")),
            "next_actions": cls._as_list(payload.get("next_actions")),
            "should_replan": cls._as_bool(payload.get("should_replan", False)),
        }

    @staticmethod
    def _extract_dict_text(response: str) -> str:
        """
        从 LLM 的输出中提取字典文本，支持 Python 和 JSON 格式。
        """
        text = str(response).strip()
        match = re.search(r"```(?:python|json)?\s*(.*?)\s*```", text, re.DOTALL)
        return (match.group(1) if match else text).strip()

    @staticmethod
    def _as_list(value: Any) -> List[Any]:
        if value is None:
            return []
        return value if isinstance(value, list) else [value]

    @staticmethod
    def _as_bool(value: Any) -> bool:
        if isinstance(value, str):
            return value.strip().lower() in {"true", "1", "yes", "是"}
        return bool(value)

    @staticmethod
    def _failure(issue: str) -> Dict[str, Any]:
        return {
            "status": "failed",
            "assessment": "无法解析 Reflection 结果",
            "issues": [issue],
            "missing_information": [],
            "corrections": [],
            "next_actions": [],
            "should_replan": False,
        }


def main() -> None:
    agent = ReflectionAgent(HelloAgentLLM())
    task = "查询订单 A001 的实付金额。"
    state = AgentState(task_id="demo", task=task, plan=[{"task": task}])
    state.record_step(task, status="success", observation="订单 A001 实付 80 元。")

    # 保持查询结果不变，先故意答错，再改正，观察反思结果是否随之改变。
    for amount, expected in [(100, "needs_revision"), (80, "pass")]:
        state.final_answer = f"订单 A001 实付 {amount} 元。"
        print(f"\n查询结果为 80 元，待检查的回答为 {amount} 元。")
        result = agent.reflect(state)
        print(f"预期 {expected}，实际 {result['status']}")
        if result["status"] != expected:
            raise AssertionError(f"反思结果与预期不符：{result}")

    print("测试通过，Reflection 识别了错误金额，也接受了修正后的回答。")


if __name__ == "__main__":
    main()
