import re
from typing import List

from ..parsers.markdown_parser import ParsedSection


TOC_TITLES = {"目录", "目次", "contents"}


_toc_item_re = re.compile(r"^\s*\d+(?:[\.\d]+)?[^\n]*\s+\d+\s*$")


def is_toc_heading(title: str) -> bool:
    t = (title or "").strip()
    # normalize: remove all spaces and casefold
    norm = "".join(t.split()).casefold()
    return norm in TOC_TITLES


def is_toc_item_line(title: str) -> bool:
    # match lines like: "1总则… 1", "2 术语和符号 2", "5钢筋公称直径检测. 11"
    t = (title or "").replace("·", " ")
    return bool(_toc_item_re.match(t))


def is_toc_block(title: str) -> bool:
    if not title:
        return False
    lines = [ln.strip() for ln in str(title).splitlines() if ln.strip()]
    if not lines:
        return False
    matches = sum(1 for ln in lines if is_toc_item_line(ln))
    return matches >= max(1, int(0.6 * len(lines)))


def collapse_toc_sections(sections: List[ParsedSection]) -> List[ParsedSection]:
    if not sections:
        return sections

    # Find any TOC-like indices: heading, block or single item lines
    toc_idxs = [i for i, s in enumerate(sections) if s.level >= 1 and (is_toc_heading(s.title) or is_toc_block(s.title) or is_toc_item_line(s.title))]
    if not toc_idxs:
        return sections

    to_remove: List[int] = []
    # Choose the earliest appearance as primary TOC
    primary_idx = toc_idxs[0]
    toc_sec = sections[primary_idx]
    toc_level = toc_sec.level
    # If this is not a canonical heading, rename; seed content with its own lines if any
    if not is_toc_heading(toc_sec.title):
        lines = [ln.strip() for ln in str(toc_sec.title).splitlines() if ln.strip()]
        toc_sec.title = "目 次"
        if lines:
            prefix = "\n".join(lines)
            toc_sec.content = prefix if not toc_sec.content else (prefix + "\n\n" + toc_sec.content)
        collected_lines: List[str] = []
    # Globally absorb all other TOC-like nodes anywhere in the document into the primary
    collected_lines: List[str] = []
    to_remove: List[int] = []
    for idx, s in enumerate(sections):
        if idx == primary_idx:
            continue
        if s.level >= toc_level and (is_toc_heading(s.title) or is_toc_block(s.title) or is_toc_item_line(s.title)):
            for ln in str(s.title).splitlines():
                if ln.strip():
                    collected_lines.append(ln.strip())
            to_remove.append(idx)

    if collected_lines:
        content_prefix = "\n".join(collected_lines)
        toc_sec.content = (content_prefix if not toc_sec.content else toc_sec.content + "\n" + content_prefix)

    if to_remove:
        # Remove in reverse to keep indices valid
        for k in sorted(set(to_remove), reverse=True):
            sections.pop(k)

    return sections


