from typing import List, Optional

from ..parsers.markdown_parser import ParsedSection
from .anchors import slugify_title


def normalize_hierarchy(sections: List[ParsedSection]) -> List[ParsedSection]:
    """
    Normalize levels so that:
    - Root remains level 0
    - Minimal positive level becomes 1
    - No jumps > 1 between consecutive headings (smooth down to prev_level+1)
    - Parent of each heading is the nearest previous heading with (level-1);
      if none, parent is the root.
    """
    if not sections:
        return sections

    # Identify root
    roots = [s for s in sections if s.level == 0]
    root = roots[0] if roots else None
    root_anchor: Optional[str] = root.anchor if root else None

    # Collect headings (exclude root) preserving order
    headings: List[ParsedSection] = [s for s in sections if s.level >= 1]
    if not headings:
        return sections

    # Shift minimal level to 1
    min_level = min(s.level for s in headings)
    shift = max(0, min_level - 1)
    if shift:
        for s in headings:
            s.level = max(1, s.level - shift)

    # Smooth jumps and rebuild parents using a stack; also demote non-node items into content
    stack: List[ParsedSection] = []
    for s in headings:
        # If this section is marked is_node=False (e.g., a numbered list item like '1 …'), append to parent content
        if getattr(s, "is_node", None) is False:
            parent = stack[-1] if stack else None
            if parent is not None:
                # append its title text as a paragraph into parent content
                para = s.title.strip()
                parent.content = (parent.content + ("\n\n" if parent.content else "") + para) if para else parent.content
            # skip adding to stack tree
            continue
        prev_level = stack[-1].level if stack else 0
        if s.level > prev_level + 1:
            s.level = prev_level + 1
        while stack and stack[-1].level >= s.level:
            stack.pop()
        s.parent_anchor = stack[-1].anchor if stack else root_anchor
        stack.append(s)

    return sections


