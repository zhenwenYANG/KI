from typing import List, Optional

from ..parsers.markdown_parser import ParsedSection
from .anchors import slugify_title


def normalize_hierarchy(sections: List[ParsedSection]) -> List[ParsedSection]:
    """
    Normalize hierarchy so that:
    - Root remains level 0
    - Headings maintain their markdown levels (1-6)
    - Parent of each heading is determined by stack-based hierarchy
    - Level 1 headings connect to root
    - Level N headings connect to the nearest previous heading at level N-1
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

    # Build proper parent-child relationships using a stack
    # Stack maintains the current ancestor chain
    stack: List[ParsedSection] = []
    
    for s in headings:
        # Skip non-node items (merge them into parent content)
        if getattr(s, "is_node", True) is False:
            parent = stack[-1] if stack else None
            if parent is not None:
                # Append title and content to parent's content
                para = s.title.strip()
                if s.content:
                    para += "\n" + s.content.strip()
                if para:
                    parent.content = (parent.content + "\n\n" if parent.content else "") + para
            continue
        
        # Pop stack until we find the correct parent level
        # Parent should be the nearest section with level = current_level - 1
        while stack and stack[-1].level >= s.level:
            stack.pop()
        
        # Determine parent
        if stack:
            # Parent is the last item in stack (should be level-1)
            s.parent_anchor = stack[-1].anchor
        else:
            # No parent in stack, connect to root
            s.parent_anchor = root_anchor
        
        # Add current section to stack
        stack.append(s)

    return sections


