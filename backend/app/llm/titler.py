import json
from typing import List, Optional
from io import BytesIO

from ..config import settings
from ..parsers.markdown_parser import ParsedSection
from ..utils.anchors import slugify_title


def _extract_plain_text_from_bytes(file_bytes: bytes, ext: str) -> str:
    if ext in [".md", ".markdown"]:
        try:
            return file_bytes.decode("utf-8", errors="ignore")
        except Exception:
            return ""
    if ext == ".docx":
        try:
            from docx import Document  # type: ignore

            doc = Document(BytesIO(file_bytes))
            paras = []
            for p in doc.paragraphs:
                t = (p.text or "").strip()
                if t:
                    paras.append(t)
            return "\n\n".join(paras)
        except Exception:
            return ""
    return ""


def _try_llm_infer_sections(text: str, file_name: str) -> List[ParsedSection]:
    """Call an OpenAI-compatible model to infer sections. Return empty on failure."""
    try:
        if not settings.OPENAI_API_KEY:
            return []
        from openai import OpenAI  # type: ignore

        client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=(settings.OPENAI_BASE_URL or None),
        )

        system_prompt = (
            "你是一个结构化文档分析助手。目标：抽取完整的标题层级树（支持形如 3.6.4 的编号），要精确到各级标题，并结合上下文判断其是否作为节点。"
            "只返回 JSON，不要包含多余文本。\n"
            "JSON 结构为：{\n"
            "  \"sections\": [\n"
            "    {\n"
            "      \"title\": string,\n"
            "      \"level\": number (1-6),\n"
            "      \"content\": string,  // 该标题下的正文汇总\n"
            "      \"link_from_parent\": string, // 父→子过渡段描述（可空）\n"
            "      \"is_node\": boolean // 结合上下文判断该标题是否应作为图谱节点\n"
            "    }, ...\n"
            "  ]\n"
            "}\n"
            "要求：\n- 保留原顺序与相对层级；\n- 标题编号（如 3.6.4）视为层级线索；\n- 若缺信息，也要给出合理层级；\n- 若不适合作为节点（如版权、页脚等），将 is_node 置为 false。"
        )
        user_prompt = "需要结构化的原文如下：\n\n" + text[:12000]

        resp = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        items = data.get("sections", [])
        if not items:
            return []

        # Normalize levels: make minimal level = 1, and avoid jumps > 1 by smoothing
        levels = [int(it.get("level", 1)) if str(it.get("level", 1)).isdigit() else 1 for it in items]
        if not levels:
            return []
        min_level = min(levels)
        # shift so min becomes 1
        for it in items:
            try:
                lv = int(it.get("level", 1))
            except Exception:
                lv = 1
            it["level"] = max(1, lv - (min_level - 1))

        # smooth jumps: ensure each item's level increases by at most 1 relative to previous non-root
        last_level = 1
        for idx, it in enumerate(items):
            lv = int(it.get("level", 1))
            if lv > last_level + 1:
                it["level"] = last_level + 1
                lv = last_level + 1
            last_level = lv

        out: List[ParsedSection] = []
        # root synthetic
        root_anchor = slugify_title(file_name) + "-root"
        out.append(ParsedSection(
            title=file_name,
            level=0,
            anchor=root_anchor,
            content="",
            start_line=0,
            end_line=0,
            parent_anchor=None,
            edge_description=None,
        ))

        # Build hierarchy by level stack (continuous tree: root -> L1 -> L2 -> ...)
        stack: List[ParsedSection] = []  # contains last section per current path
        for i, it in enumerate(items):
            title = str(it.get("title", f"Section {i+1}"))
            level_raw = it.get("level", 1)
            try:
                level = int(level_raw)
            except Exception:
                level = 1
            level = 1 if level < 1 else (6 if level > 6 else level)
            content_text = str(it.get("content", "")).strip()
            link = str(it.get("link_from_parent", "")).strip()
            is_node = it.get("is_node", True)
            if isinstance(is_node, str):
                is_node = is_node.lower() != "false"
            # If INCLUDE_ALL_HEADINGS is true, override to include all
            if settings.INCLUDE_ALL_HEADINGS:
                is_node = True
            if not is_node:
                # skip non-node headings, but keep their level context for children by not pushing to stack
                while stack and stack[-1].level >= level:
                    stack.pop()
                continue

            # determine parent by levels
            while stack and stack[-1].level >= level:
                stack.pop()
            parent_anchor: Optional[str] = stack[-1].anchor if stack else root_anchor

            anchor = f"{slugify_title(title)}-{i}"
            sec = ParsedSection(
                title=title,
                level=level,
                anchor=anchor,
                content=content_text,
                start_line=0,
                end_line=0,
                parent_anchor=parent_anchor,
                edge_description=link,
                page_idx=None,
            )
            out.append(sec)
            stack.append(sec)

        return out
    except Exception:
        return []


async def infer_structure_with_llm_if_needed(sections: List[ParsedSection], file_bytes: bytes, ext: str, file_name: str) -> List[ParsedSection]:
    """If model infer is enabled, always try LLM on the full document text; fall back gracefully."""
    if not settings.MODEL_ENABLE_TITLE_INFER:
        return sections

    full_text = _extract_plain_text_from_bytes(file_bytes, ext)
    llm_sections = _try_llm_infer_sections(full_text, file_name) if full_text else []
    if llm_sections:
        return llm_sections

    # Fallbacks
    # 1) If parser already produced headings, keep them
    if any(s.level >= 1 for s in sections):
        return sections

    # 2) Heuristic split by paragraphs
    root = sections[0] if sections else ParsedSection(
        title=file_name, level=0, anchor="doc-root", content=full_text, start_line=0, end_line=0, parent_anchor=None, edge_description=None
    )
    paragraphs = [p.strip() for p in (root.content or full_text or "").split("\n\n") if p.strip()]
    inferred: List[ParsedSection] = []
    root_anchor = slugify_title(root.title) + "-root"

    inferred.append(ParsedSection(
        title=root.title,
        level=0,
        anchor=root_anchor,
        content="",
        start_line=0,
        end_line=0,
        parent_anchor=None,
        edge_description=None,
    ))

    for i, para in enumerate(paragraphs):
        title = para.split("\n")[0][:40] or f"Section {i+1}"
        anchor = f"sec-{i+1}"
        inferred.append(ParsedSection(
            title=title,
            level=1,
            anchor=anchor,
            content=para,
            start_line=0,
            end_line=0,
            parent_anchor=root_anchor,
            edge_description="",
        ))

    return inferred if inferred else sections


def document_has_headings(sections: List[ParsedSection]) -> bool:
    return any(s.level >= 1 for s in sections)


def build_paragraph_chain_with_llm(md_text: str, file_name: str) -> List[ParsedSection]:
    """When the document has no headings, split into paragraphs and use LLM to title each.

    - Create a root section using file_name
    - Split md_text by blank lines into paragraphs
    - Call LLM to generate a short title (<= 30 chars) for each paragraph
    - Build sections of level=1 for paragraph 1, then level=2 for others with parent chaining (1->2->3...) to reflect sequence
    """
    # Fallback to simple split if LLM not available
    paras = [p.strip() for p in (md_text or "").split("\n\n") if p.strip()]
    if not paras:
        root_anchor = slugify_title(file_name) + "-root"
        return [ParsedSection(title=file_name, level=0, anchor=root_anchor, content="", start_line=0, end_line=0, parent_anchor=None, edge_description=None)]

    titles: List[str] = []
    if settings.OPENAI_API_KEY and settings.MODEL_ENABLE_TITLE_INFER:
        try:
            from openai import OpenAI  # type: ignore
            client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))
            system = (
                "你是一个技术文档编辑助手。请为给定的段落生成简洁的中文小标题：\n"
                "- 每个标题不超过30个字符；避免冗长；\n"
                "- 不要添加序号；不要使用引号；\n"
                "- 保留段落核心主题词；\n"
                "输出JSON：{titles:[""标题1"",""标题2"",...]}")
            user = json.dumps({"paragraphs": paras[:50]}, ensure_ascii=False)
            resp = client.chat.completions.create(
                model=(settings.VALIDATION_MODEL or settings.OPENAI_MODEL),
                messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
                temperature=0.2,
            )
            content = resp.choices[0].message.content or "{}"
            data = json.loads(content)
            t = data.get("titles", [])
            if isinstance(t, list) and t:
                titles = [str(x).strip() or f"段落{i+1}" for i, x in enumerate(t)]
        except Exception:
            titles = []
    if not titles:
        titles = [p.split("\n")[0][:30] or f"段落{i+1}" for i, p in enumerate(paras)]

    sections: List[ParsedSection] = []
    root_anchor = slugify_title(file_name) + "-root"
    sections.append(ParsedSection(title=file_name, level=0, anchor=root_anchor, content="", start_line=0, end_line=0, parent_anchor=None, edge_description=None))

    prev_anchor = root_anchor
    for i, (t, p) in enumerate(zip(titles, paras)):
        anchor = f"{slugify_title(t)}-{i}"
        level = 1 if i == 0 else 2
        parent_anchor = prev_anchor
        sections.append(ParsedSection(title=t, level=level, anchor=anchor, content=p, start_line=0, end_line=0, parent_anchor=parent_anchor, edge_description="", page_idx=None))
        prev_anchor = anchor

    return sections


