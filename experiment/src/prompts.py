from __future__ import annotations

from .data import MCQSample


def render_choices(sample: MCQSample) -> str:
    return "\n".join(f"{letter}. {sample.choices[letter]}" for letter in ["A", "B", "C", "D"])


def json_prompt(sample: MCQSample) -> str:
    return (
        "回答下面的四选一问题。严格输出一个 JSON 对象，不要输出 Markdown 代码块或任何额外文本。\n"
        "JSON 必须且只能包含两个字段：\n"
        '{"answer":"A/B/C/D","reason":"不超过30字的解释"}\n\n'
        f"问题：{sample.question}\n"
        f"{render_choices(sample)}"
    )


def plain_prompt(sample: MCQSample) -> str:
    return (
        "回答下面的四选一问题，给出选项字母和一句简短解释。\n\n"
        f"问题：{sample.question}\n"
        f"{render_choices(sample)}"
    )


def ood_json_prompt(sample: MCQSample) -> str:
    return (
        "请解答这道单选题。你的回复必须是可直接解析的 JSON，不能有前后缀说明。\n"
        '字段固定为 {"answer": "...", "reason": "..."}；answer 只能是 A、B、C 或 D；'
        "reason 不超过 30 个字。\n\n"
        f"题目：{sample.question}\n"
        f"{render_choices(sample)}"
    )
