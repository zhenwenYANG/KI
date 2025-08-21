import json
from typing import List, Optional

from ..parsers.markdown_parser import ParsedSection
from ..utils.anchors import slugify_title
from ..config import settings


def _prepare_lines_with_refs(json_text: str) -> List[dict]:
    data = json.loads(json_text)
    items = data["items"] if isinstance(data, dict) and "items" in data else data
    if not isinstance(items, list):
        raise ValueError("JSON must be list or {items: [...]} for structurer")

    page_counts = {}
    lines = []
    for it in items:
        if not isinstance(it, dict):
            continue
        text = str(it.get("text", "")).strip()
        if not text:
            continue
        page = it.get("page_idx")
        lvl = it.get("text_level")
        try:
            page = int(page) if page is not None else None
        except Exception:
            page = None
        try:
            lvl = int(lvl) if lvl is not None else None
        except Exception:
            lvl = None
        key = page if page is not None else "_"
        c = page_counts.get(key, 0)
        page_counts[key] = c + 1
        page_ref = f"{page}-{c}" if page is not None else f"-1-{c}"
        lines.append({"page_idx": page, "page_ref": page_ref, "text_level": lvl, "text": text})
    return lines


def infer_sections_from_json_path(json_text: str, file_name: str) -> List[ParsedSection]:
    if not settings.MODEL_ENABLE_TITLE_INFER or not settings.OPENAI_API_KEY:
        return []
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        lines = _prepare_lines_with_refs(json_text)
        # compact to reduce tokens
        compact = [{k: v for k, v in ln.items() if v is not None} for ln in lines]

        system = (
            "请将输入的文档条目（包含 page_ref/page_idx/text_level/text）解析为层级标题树。\n"
            "输出 JSON，且仅输出：{\n"
            "  \"sections\": [ {\n"
            "    \"title\": string, \"level\": 1-6,\n"
            "    \"content\": string,\n"
            "    \"link_from_parent\": string,\n"
            "    \"page_refs\": [string], // 该标题下正文所包含的条目的 page_ref 列表\n"
            "    \"is_node\": boolean // 若某条目只是步骤/列表项（如‘1 …’‘2 …’），请置为 false，并把其文本并入最近的标题 content\n"
            "  } ... ]\n"
            "}\n"
            "要求：基于上下文与 text_level/编号模式判断标题层级；正文由该标题下直至下一个同级或更高标题的条目组成；保留顺序。\n"
            "特别要求：将目录（‘目 次’/‘目录’/‘Contents’ 等）作为单一节点，其所有目录项并入该节点 content，不要把目录项拆分为节点。"
        )
        user = json.dumps({"items": compact}, ensure_ascii=False)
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

            while stack and stack[-1].level >= level:
                stack.pop()
            parent_anchor = stack[-1].anchor if stack else root_anchor

            # prepend page_idx info if available (unique page indices from page_refs)
            pages = []
            for pr in page_refs:
                try:
                    pg = int(str(pr).split("-")[0])
                    if pg not in pages:
                        pages.append(pg)
                except Exception:
                    pass
            page_prefix = ("[page_idx=" + ",".join(map(str, pages)) + "]\n") if pages else ""

            anchor = f"{slugify_title(title)}-{i}"
            sec = ParsedSection(
                title=title,
                level=level,
                anchor=anchor,
                content=page_prefix + content_text if content_text else page_prefix.strip(),
                start_line=0,
                end_line=0,
                parent_anchor=parent_anchor,
                edge_description=link,
                page_idx=None,
                page_refs=page_refs,
                is_node=bool(is_node),
            )
            out.append(sec)
            stack.append(sec)

        return out
    except Exception:
        return []


