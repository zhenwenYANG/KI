from typing import List
import json

from ..parsers.markdown_parser import ParsedSection
from ..config import settings


def validate_and_fix_sections(sections: List[ParsedSection]) -> List[ParsedSection]:
    if not settings.MODEL_ENABLE_VALIDATION:
        return sections
    if not settings.OPENAI_API_KEY:
        return sections
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        # Prepare a compact payload to keep tokens small
        arr = [
            {
                "title": s.title,
                "level": s.level,
                "parent": s.parent_anchor,
            }
            for s in sections
        ]
        system = (
            "校验并修正标题层级为连续树：根(level=0)→一级(level=1)→二级(level=2)…；\n"
            "每个节点的父级必须是上一个更高一级(level-1)的最近祖先；\n"
            "若存在跳级或错误父子关系，请只修正 level（必要时可微调父子关系），保持顺序不变。\n"
            "只返回 JSON：{sections:[{level:number}]}, 与输入顺序一一对应。"
        )
        user = json.dumps({"sections": arr}, ensure_ascii=False)
        model = settings.VALIDATION_MODEL or settings.OPENAI_MODEL
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        fixed = data.get("sections", [])
        if len(fixed) != len(sections):
            return sections
        # Apply fixed levels
        for s, f in zip(sections, fixed):
            try:
                s.level = int(f.get("level", s.level))
            except Exception:
                pass
        return sections
    except Exception:
        return sections



def refine_nodes_with_llm(sections: List[ParsedSection], md_text: str) -> List[ParsedSection]:
    """Use LLM to classify each section as a real heading node vs. enumerated list/step.

    - Input order preserved; only toggles is_node for level>=1 sections
    - Heuristics already applied; this adds semantic validation based on titles and brief content
    - If no API key or model disabled, returns sections unchanged
    """
    if not settings.MODEL_ENABLE_VALIDATION:
        return sections
    if not settings.OPENAI_API_KEY:
        return sections
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        # Compact the payload: provide title, level, first 120 chars of content, and parent hint (nearest previous heading)
        arr = []
        last_heading_stack: List[str] = []
        for s in sections:
            if s.level == 0:
                last_heading_stack = [s.title]
                arr.append({"title": s.title, "level": s.level, "content": "", "parent_title": None})
                continue
            # maintain simple stack of titles by level
            while len(last_heading_stack) > s.level:
                last_heading_stack.pop()
            parent_title = last_heading_stack[-1] if last_heading_stack else None
            if len(last_heading_stack) < s.level:
                # pad to current level
                last_heading_stack += [sections[0].title] * (s.level - len(last_heading_stack))
            last_heading_stack = (last_heading_stack[: s.level] + [s.title]) if s.level >= 1 else last_heading_stack
            content_sample = (s.content or "").strip().replace("\n", " ")[:160]
            arr.append({
                "title": s.title,
                "level": s.level,
                "content": content_sample,
                "parent_title": parent_title,
            })

        system = (
            "你是结构化解析助手，请判断每个条目是否为‘真实标题节点’还是‘枚举/步骤/条款（应并入父标题正文）’。\n"
            "规则：\n"
            "- 真实标题：章节/小节标题，如 ‘4 混凝土…’ ‘4.4 电磁感应法’ ‘4.4.2 …’。\n"
            "- 非节点（并入正文）：序号/步骤/条款，如以 ‘1 ’‘2 ’‘（1）’‘一、’ 开头的短句（例如‘1 根据…’‘2 应…’），或只是说明性的单句，且其上级标题类似‘…准备工作’‘…步骤’等。\n"
            "- 输出仅 JSON：{items:[{is_node:boolean}]}, 顺序与输入一一对应，不要包含多余文字。\n"
        )
        user = json.dumps({"doc_hint": (md_text or "")[:1200], "items": arr[:1500]}, ensure_ascii=False)
        model = settings.VALIDATION_MODEL or settings.OPENAI_MODEL
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.0,
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        items = data.get("items", [])
        if len(items) != len(sections):
            return sections
        for s, it in zip(sections, items):
            try:
                val = it.get("is_node", None)
                if val is not None:
                    s.is_node = bool(val)
            except Exception:
                pass
        return sections
    except Exception:
        return sections

