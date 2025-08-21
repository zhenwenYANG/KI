from typing import List
import json
import re

from .markdown_parser import ParsedSection
from ..utils.anchors import slugify_title


def _is_path_json(items: List[dict]) -> bool:
    # Heuristic: path JSON has 'text' and maybe 'text_level', not 'title'
    return any(isinstance(it, dict) and "text" in it for it in items) and not any(
        isinstance(it, dict) and "title" in it for it in items
    )


def _infer_level_from_text(text: str) -> int:
    t = text.strip()
    # Require either dotted numbering (e.g., 2.1, 4.4.2) or a clear number+space pattern for headings
    m = re.match(r"^(\d+(?:[\.．]\d+){1,5})\s*", t)
    if m:
        return min(6, re.sub(r"[^\.．]", "", m.group(1)).count('.') + re.sub(r"[^\.．]", "", m.group(1)).count('．') + 1)
    # Single leading number with explicit separator treated cautiously
    if re.match(r"^\d+\s+\S+", t):
        return 1
    # Also support patterns like "4混凝土保护层厚度…" (digit immediately followed by title char)
    if re.match(r"^\d+[^\d\s].+", t):
        return 1
    return 0


# 认定为“列表项”的更严格规则：
# - 数字后必须跟分隔符（空格/顿号/句点/全角点/右括号/冒号）之一
_list_item_re = re.compile(r"^\s*(?:\(?\d+\)?[、\.．\)：:]\s+|\d+\s+|[一二三四五六七八九十]+[、\.．]\s+)\S+")

def _is_compact_numbered_item(text: str) -> bool:
    t = text.strip()
    # 紧凑样式：数字后直接跟动词/功能词，常见于步骤说明，如“1采用…/2应…/3根据…/4测量…”
    return bool(re.match(r"^[1-9](?=[^\d\s])", t) and re.match(r"^[1-9][^\d\s]{0,2}(采用|应|宜|不应|必须|可以|需|需要|根据|将|测量|记录|标记|固定)", t))


def _is_probable_list_item(text: str, in_enumerative_parent: bool = False) -> bool:
    t = text.strip()
    if _list_item_re.match(t):
        return True
    if in_enumerative_parent and _is_compact_numbered_item(t):
        return True
    return False


def _is_enumerative_parent(title: str) -> bool:
    t = (title or '').strip()
    # normalize spaces
    t_norm = ''.join(t.split())
    # common cues for enumerations
    cues = ['如下', '下列', '步骤', '准备工作', '要求', '应', '方法', '注意事项', '说明', '用词说明', '用词', '释义']
    return t.endswith('：') or any(c in t_norm for c in cues)


def parse_content_list_json(text: str, file_name: str) -> List[ParsedSection]:
    data = json.loads(text)
    if isinstance(data, dict) and "items" in data:
        items = data["items"]
    else:
        items = data
    if not isinstance(items, list):
        raise ValueError("Invalid JSON format: expected list or {items:[...]}")

    sections: List[ParsedSection] = []
    root_anchor = slugify_title(file_name) + "-root"
    root = ParsedSection(
        title=file_name,
        level=0,
        anchor=root_anchor,
        content="",
        start_line=0,
        end_line=0,
        parent_anchor=None,
        edge_description=None,
        page_idx=None,
    )
    sections.append(root)

    if _is_path_json(items):
        # Stream parsing: 'text', optional 'text_level', 'page_idx'
        stack: List[ParsedSection] = []
        # Track per-page serial to produce page_ref like "0-0", "0-1" for frontend
        page_serials: dict = {}
        for idx, it in enumerate(items):
            if not isinstance(it, dict):
                continue
            text_val = str(it.get("text", "")).strip()
            if not text_val:
                continue
            lvl = it.get("text_level")
            level = 0
            try:
                if lvl is not None:
                    level = int(lvl)
            except Exception:
                level = 0
            if level <= 0:
                level = _infer_level_from_text(text_val)
            page = it.get("page_idx")
            # Compute page_ref "<page>-<serial>"
            serial_key = page if page is not None else "_"
            serial = page_serials.get(serial_key, 0)
            page_serials[serial_key] = serial + 1
            page_ref = f"{page}-{serial}" if page is not None else f"-1-{serial}"

            current_parent = stack[-1] if stack else None
            # Demote probable list items under enumerative parent into content
            # 即便规则推断为 level=1（如“1 xxx”），若父级为“准备工作/步骤/要求”等枚举性标题，则视为列表项并入父级正文
            if current_parent and _is_enumerative_parent(current_parent.title) and _is_probable_list_item(text_val, in_enumerative_parent=True):
                meta_parts = []
                if page is not None:
                    meta_parts.append(f"[page_idx={page}]")
                if page_ref:
                    meta_parts.append(f"[page_refs={page_ref}]")
                prefix = ("\n".join(meta_parts) + ("\n" if meta_parts else ""))
                if current_parent.content:
                    current_parent.content += "\n\n" + prefix + text_val
                else:
                    current_parent.content = prefix + text_val
                # treat as paragraph, do not create a heading node
                level = 0
                continue

            if 1 <= level <= 6 and not (current_parent and _is_enumerative_parent(current_parent.title) and _is_probable_list_item(text_val, in_enumerative_parent=True)):
                # Heading
                while stack and stack[-1].level >= level:
                    stack.pop()
                parent_anchor = stack[-1].anchor if stack else root_anchor
                anchor = f"{slugify_title(text_val)}-{idx}"
                sec = ParsedSection(
                    title=text_val,
                    level=level,
                    anchor=anchor,
                    content="",
                    start_line=0,
                    end_line=0,
                    parent_anchor=parent_anchor,
                    edge_description="",
                    page_idx=None,
                )
                sections.append(sec)
                stack.append(sec)
            else:
                # Paragraph to current top section
                if stack:
                    cur = stack[-1]
                    meta_parts = []
                    if page is not None:
                        meta_parts.append(f"[page_idx={page}]")
                    if page_ref:
                        meta_parts.append(f"[page_refs={page_ref}]")
                    prefix = ("\n".join(meta_parts) + ("\n" if meta_parts else ""))
                    if cur.content:
                        cur.content += "\n\n" + prefix + text_val
                    else:
                        cur.content = prefix + text_val
                else:
                    # Attach to root content if no heading yet
                    meta_parts = []
                    if page is not None:
                        meta_parts.append(f"[page_idx={page}]")
                    if page_ref:
                        meta_parts.append(f"[page_refs={page_ref}]")
                    prefix = ("\n".join(meta_parts) + ("\n" if meta_parts else ""))
                    if root.content:
                        root.content += "\n\n" + prefix + text_val
                    else:
                        root.content = prefix + text_val
        # Ensure level-1 headings have root as parent
        for s in sections:
            if s.level == 1 and s.parent_anchor is None:
                s.parent_anchor = root_anchor
    else:
        # Structured items: title/level/description/page_idx
        stack: List[ParsedSection] = []
        for i, it in enumerate(items):
            title = str(it.get("title", f"Section {i+1}"))
            level = int(it.get("level", 1))
            level = 1 if level < 1 else (6 if level > 6 else level)
            body = str(it.get("description", ""))
            page_idx = it.get("page_idx", None)

            # 若父级为枚举/说明类标题，且本项看似列表项，则并入父级正文，不创建节点
            current_parent = stack[-1] if stack else None
            if current_parent and _is_enumerative_parent(current_parent.title) and _is_probable_list_item(title, in_enumerative_parent=True):
                meta_parts = []
                if page_idx is not None:
                    meta_parts.append(f"[page_idx={page_idx}]")
                # 为结构化分支生成简单的序号引用
                meta_parts.append(f"[page_refs={page_idx}-0]" if page_idx is not None else "[page_refs=-1-0]")
                prefix = ("\n".join(meta_parts) + ("\n" if meta_parts else ""))
                merged_text = title.strip()
                if body.strip():
                    merged_text += "\n" + body.strip()
                if current_parent.content:
                    current_parent.content += "\n\n" + prefix + merged_text
                else:
                    current_parent.content = prefix + merged_text
                # 跳过创建节点
                continue
            while stack and stack[-1].level >= level:
                stack.pop()
            parent_anchor = stack[-1].anchor if stack else root_anchor
            anchor = f"{slugify_title(title)}-{i}"
            prefix = f"[page_idx={page_idx}]\n" if page_idx is not None else ""
            sec = ParsedSection(
                title=title,
                level=level,
                anchor=anchor,
                content=prefix + body if body else prefix.strip(),
                start_line=0,
                end_line=0,
                parent_anchor=parent_anchor,
                edge_description="",
                page_idx=page_idx,
            )
            sections.append(sec)
            stack.append(sec)

    return sections


