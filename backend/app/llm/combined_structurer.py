import json
from typing import List

from ..parsers.markdown_parser import ParsedSection
from ..utils.anchors import slugify_title
from ..config import settings


def infer_sections_from_md_and_json(md_text: str, json_text: str, file_name: str) -> List[ParsedSection]:
    if not settings.MODEL_ENABLE_TITLE_INFER or not settings.OPENAI_API_KEY:
        return []
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        # Compact JSON items (page_idx, text_level, text)
        data = json.loads(json_text)
        items = data["items"] if isinstance(data, dict) and "items" in data else data
        compact = []
        if isinstance(items, list):
            for it in items:
                if not isinstance(it, dict):
                    continue
                tv = str(it.get("text", "")).strip()
                if not tv:
                    continue
                compact.append({
                    "page_idx": it.get("page_idx"),
                    "text_level": it.get("text_level"),
                    "text": tv,
                })

        system = (
            "你将结合 Markdown 文本与按页提取的 JSON 条目来生成精确的目录层级树。\n"
            "要求：\n"
            "- 节点仅限真实标题（一级至多级），用 level 1-6 表示；\n"
            "- 列表/步骤/条款（如‘1 …’‘2 …’）一律并入最近标题的 content，不作为节点；\n"
            "- 目录（目次/目录/Contents/目 次）仅作为一个节点，其目录项全部并入该节点 content，不得扩散为独立节点；\n"
            "- 输出 JSON 结构：{sections:[{title, level(1-6), content, link_from_parent, page_refs:[string], is_node:boolean}]}，保持输入顺序；\n"
            "- page_refs 为并入该标题正文的 JSON 条目的分页引用列表，格式 page-idx-serial，如 10-0,10-1；\n"
        )
        user = json.dumps({
            "markdown": md_text[:40000],
            "json_items": compact[:4000],
        }, ensure_ascii=False)

        resp = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0.1,
        )
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        items = data.get("sections", [])
        if not items:
            return []

        out: List[ParsedSection] = []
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
            page_idx=None,
            page_refs=None,
            is_node=True,
        ))

        stack: List[ParsedSection] = []
        for i, it in enumerate(items):
            title = str(it.get("title", f"Section {i+1}"))
            try:
                level = int(it.get("level", 1))
            except Exception:
                level = 1
            level = 1 if level < 1 else (6 if level > 6 else level)
            content_text = str(it.get("content", "")).strip()
            link = str(it.get("link_from_parent", "")).strip()
            page_refs = it.get("page_refs", []) or []
            is_node = it.get("is_node", True)
            if isinstance(is_node, str):
                is_node = is_node.lower() != "false"
            if settings.INCLUDE_ALL_HEADINGS:
                # Allow override, but still demote explicit non-node entries
                is_node = bool(is_node)

            # Parent by level
            while stack and stack[-1].level >= level:
                stack.pop()
            parent_anchor = stack[-1].anchor if stack else root_anchor

            # Prefix page indices (distinct)
            pages = []
            for pr in page_refs:
                try:
                    pg = int(str(pr).split("-")[0])
                    if pg not in pages:
                        pages.append(pg)
                except Exception:
                    pass
            meta_prefix = []
            if pages:
                meta_prefix.append("[page_idx=" + ",".join(map(str, pages)) + "]")
            if page_refs:
                meta_prefix.append("[page_refs=" + ",".join(map(str, page_refs)) + "]")
            meta_str = ("\n".join(meta_prefix) + ("\n" if meta_prefix else ""))

            anchor = f"{slugify_title(title)}-{i}"
            sec = ParsedSection(
                title=title,
                level=level,
                anchor=anchor,
                content=meta_str + content_text if content_text else meta_str.strip(),
                start_line=0,
                end_line=0,
                parent_anchor=parent_anchor,
                edge_description=link,
                page_idx=None,
                page_refs=page_refs,
                is_node=bool(is_node),
            )
            out.append(sec)
            if sec.is_node:
                stack.append(sec)

        return out
    except Exception:
        return []


