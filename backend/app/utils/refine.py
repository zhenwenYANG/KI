import re
from typing import List, Set, Optional

from ..parsers.markdown_parser import ParsedSection


_page_tail_re = re.compile(r"\s*[\.。…·\-:：]*\s*\d+\s*$")
_spaces_re = re.compile(r"\s+")
_punct_re = re.compile(r"[\s\-_:：·，,。．\.（）()\[\]{}<>·•·]+")
_trailing_english_re = re.compile(r"\s*[A-Za-z][A-Za-z0-9 /\-_,.:;]*$")
_chapter_num_re = re.compile(r"^\s*([0-9]{1,3})(?:[\.．]([0-9]{1,3}))?")


def normalize_title_for_match(title: str) -> str:
    t = (title or "").strip()
    # drop trailing page number like "… 11" or " 2"
    t = _page_tail_re.sub("", t)
    # drop trailing english translation part
    t = _trailing_english_re.sub("", t)
    # remove punctuation and spaces entirely to make matching tolerant to formatting
    t = _punct_re.sub("", t)
    return t.strip()


def align_with_markdown(sections: List[ParsedSection], md_titles: Set[str]) -> List[ParsedSection]:
    """
    Demote any section not present in Markdown headings into content of nearest parent.
    Keeps order; only sections with level>=1 and title not in md_titles will be folded.
    """
    if not sections:
        return sections

    # Build set with normalized titles
    md_norm = {normalize_title_for_match(x) for x in md_titles}

    out: List[ParsedSection] = []
    stack: List[ParsedSection] = []

    for s in sections:
        if s.level == 0:
            out.append(s)
            stack = [s]
            continue
        norm_title = normalize_title_for_match(s.title)
        keep_as_node = norm_title in md_norm and (getattr(s, "is_node", True) is not False)
        # Guard: strong numeric chapter boundary like "4 …" should not be folded into a "3 …" parent
        if not keep_as_node:
            def chapter_head_num(t: str) -> Optional[str]:
                m = _chapter_num_re.match(t or "")
                return m.group(1) if m else None
            curr_num = chapter_head_num(s.title)
            parent_num = chapter_head_num(stack[-1].title) if stack else None
            if curr_num and parent_num and curr_num != parent_num:
                # likely a new chapter start; keep it as node
                keep_as_node = True
        if not keep_as_node:
            # choose nearest ancestor whose level < current level to append content
            parent = None
            for cand in reversed(stack):
                if cand.level < s.level:
                    parent = cand
                    break
            if parent is None and stack:
                parent = stack[0]  # fallback to root
            if parent is not None:
                para = s.content if s.content else s.title
                if para:
                    parent.content = (parent.content + ("\n\n" if parent.content else "") + para) if parent.content else para
            # do not push onto stack, skip adding to out
            continue
        # maintain continuous levels by stack
        while stack and stack[-1].level >= s.level:
            stack.pop()
        s.parent_anchor = stack[-1].anchor if stack else out[0].anchor
        out.append(s)
        stack.append(s)

    return out


def should_align_with_markdown(sections: List[ParsedSection], md_titles: Set[str], min_overlap_ratio: float = 0.25) -> bool:
    """Return True only if markdown headings significantly overlap with candidate section titles.
    This avoids cross-document contamination when md/json are not from the same file.
    """
    if not sections or not md_titles:
        return False
    md_norm = {normalize_title_for_match(x) for x in md_titles if x}
    cand_titles = {normalize_title_for_match(s.title) for s in sections if s and s.level >= 1 and s.title}
    if not md_norm or not cand_titles:
        return False
    inter = len({t for t in cand_titles if t in md_norm and t})
    ratio = inter / max(1, len(cand_titles))
    return ratio >= min_overlap_ratio


def _extract_major_number(title: str) -> Optional[int]:
    m = _chapter_num_re.match(title or "")
    try:
        return int(m.group(1)) if m else None
    except Exception:
        return None


def enforce_numeric_chapter_boundaries(sections: List[ParsedSection]) -> List[ParsedSection]:
    """Promote lines like '4 …' to level-1 nodes if they were misclassified as content under '3.*'.
    Rules:
    - If a section title starts with a major number and major != current top-level major, force is_node=True, level=1
    - Reassign parent_anchor to root for such promoted chapters
    """
    if not sections:
        return sections
    root = sections[0] if sections and sections[0].level == 0 else None
    last_major: Optional[int] = None
    for s in sections:
        if s.level == 1 and getattr(s, "is_node", True):
            last_major = _extract_major_number(s.title)
            continue
        maj = _extract_major_number(s.title)
        if maj is None:
            continue
        if last_major is None:
            last_major = maj
            continue
        if maj != last_major and (getattr(s, "is_node", True) is False or s.level > 1):
            # promote this to chapter node
            s.is_node = True
            s.level = 1
            s.parent_anchor = root.anchor if root else s.parent_anchor
            last_major = maj
    return sections


