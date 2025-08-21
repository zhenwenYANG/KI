import re
from dataclasses import dataclass
from typing import List, Optional
from ..utils.anchors import slugify_title


@dataclass
class ParsedSection:
    title: str
    level: int  # 0 for root doc, 1..6 for headings
    anchor: str
    content: str
    start_line: int
    end_line: int
    parent_anchor: Optional[str]
    edge_description: Optional[str]
    page_idx: Optional[int] = None
    page_refs: Optional[List[str]] = None
    is_node: Optional[bool] = None


def parse_markdown_document(text: str, file_name: str) -> List[ParsedSection]:
    lines = text.splitlines()
    heading_re = re.compile(r"^(#{1,6})\s+(.*)")
    numbered_heading_re = re.compile(r"^(\d+(?:\.\d+){0,5})\s+(.+)$")

    headings = []  # (line_idx, level, title)
    for idx, line in enumerate(lines):
        m = heading_re.match(line)
        if m:
            level = len(m.group(1))
            title = m.group(2).strip()
            headings.append((idx, level, title))
            continue
        # Support number-headed lines as headings when no '#' provided
        m2 = numbered_heading_re.match(line.strip())
        if m2:
            number = m2.group(1)
            title_text = m2.group(2)
            level = min(6, number.count('.') + 1)
            title = f"{number} {title_text}".strip()
            headings.append((idx, level, title))

    sections: List[ParsedSection] = []

    if not headings:
        # Treat whole doc as one root section; LLM may enhance later
        root_title = file_name
        root_anchor = slugify_title(root_title)
        content = text.strip()
        sections.append(ParsedSection(
            title=root_title,
            level=0,
            anchor=root_anchor,
            content=content,
            start_line=0,
            end_line=len(lines) - 1,
            parent_anchor=None,
            edge_description=None,
        ))
        return sections

    # Build hierarchical relationships using a stack
    # First, create synthetic root if top-level heading is not level 1
    stack: List[ParsedSection] = []

    # Compute boundaries for each heading
    for i, (idx, level, title) in enumerate(headings):
        start = idx + 1
        end = (headings[i + 1][0] - 1) if i + 1 < len(headings) else (len(lines) - 1)
        anchor_base = slugify_title(title)
        anchor = f"{anchor_base}-{i}"
        content = "\n".join(lines[start:end + 1]).strip()

        # Determine parent by stack
        while stack and stack[-1].level >= level:
            stack.pop()

        parent_anchor = stack[-1].anchor if stack else None

        # Edge description is parent's text between parent's heading and this heading
        edge_description = None
        if stack:
            parent = stack[-1]
            # parent's edge description to first child: parent's content before first lower or same level heading in its range.
            # Approximate by first non-empty paragraph of parent's content
            paragraphs = [p.strip() for p in (parent.content or "").split("\n\n") if p.strip()]
            edge_description = paragraphs[0] if paragraphs else ""

        section = ParsedSection(
            title=title,
            level=level,
            anchor=anchor,
            content=content,
            start_line=start,
            end_line=end,
            parent_anchor=parent_anchor,
            edge_description=edge_description,
        )
        sections.append(section)
        stack.append(section)

    # Prepend a synthetic root representing the document filename
    doc_title = file_name
    root_anchor = slugify_title(doc_title) + "-root"
    root_section = ParsedSection(
        title=doc_title,
        level=0,
        anchor=root_anchor,
        content="",
        start_line=0,
        end_line=len(lines) - 1,
        parent_anchor=None,
        edge_description=None,
    )
    sections.insert(0, root_section)

    # Connect first-level headings to root via edges
    for s in sections:
        if s.level == 1 and s.parent_anchor is None:
            s.parent_anchor = root_anchor
            s.edge_description = ""

    return sections


