from dataclasses import dataclass
from typing import List, Optional
from docx import Document  # type: ignore
from io import BytesIO
import re

from .markdown_parser import ParsedSection
from ..utils.anchors import slugify_title


def _heading_level(style_name: str) -> Optional[int]:
    if not style_name:
        return None
    # Typical: 'Heading 1'...'Heading 6', may vary with locale
    m = re.search(r"(Heading|标题)\s*(\d)", style_name, re.IGNORECASE)
    if m:
        try:
            lvl = int(m.group(2))
            if 1 <= lvl <= 6:
                return lvl
        except Exception:
            return None
    return None


def parse_docx_document(stream: BytesIO, file_name: str) -> List[ParsedSection]:
    doc = Document(stream)

    sections: List[ParsedSection] = []
    stack: List[ParsedSection] = []
    para_buffer_per_section: List[str] = []  # not used directly; we store inside section.content

    def new_section(title: str, level: int, index: int, parent_anchor: Optional[str]) -> ParsedSection:
        anchor = f"{slugify_title(title)}-{index}"
        edge_description = None
        if parent_anchor is not None and stack:
            parent = stack[-1]
            paragraphs = [p.strip() for p in (parent.content or "").split("\n\n") if p.strip()]
            edge_description = paragraphs[0] if paragraphs else ""
        return ParsedSection(
            title=title,
            level=level,
            anchor=anchor,
            content="",
            start_line=0,
            end_line=0,
            parent_anchor=parent_anchor,
            edge_description=edge_description,
            page_idx=None,
        )

    index = 0
    for para in doc.paragraphs:
        text = (para.text or "").strip()
        level = _heading_level(getattr(para.style, "name", "") or "")
        if level is not None and text:
            # close current top section context as we switch to a new heading
            while stack and stack[-1].level >= level:
                stack.pop()
            parent_anchor = stack[-1].anchor if stack else None
            section = new_section(text, level, index, parent_anchor)
            sections.append(section)
            stack.append(section)
            index += 1
        else:
            if stack:
                # append to current section content
                cur = stack[-1]
                if cur.content:
                    cur.content += "\n\n" + text
                else:
                    cur.content = text
            else:
                # No heading encountered yet; accumulate as document-level text later
                pass

    if not sections:
        # No headings; flatten paragraphs into one root section
        full_text = "\n\n".join((p.text or "").strip() for p in doc.paragraphs if (p.text or "").strip())
        root_title = file_name
        root_anchor = slugify_title(root_title)
        return [ParsedSection(
            title=root_title,
            level=0,
            anchor=root_anchor,
            content=full_text,
            start_line=0,
            end_line=0,
            parent_anchor=None,
            edge_description=None,
            page_idx=None,
        )]

    # Prepend a synthetic root using file name to ensure root = document name
    doc_title = file_name
    root_anchor = slugify_title(doc_title) + "-root"
    root_section = ParsedSection(
        title=doc_title,
        level=0,
        anchor=root_anchor,
        content="",
        start_line=0,
        end_line=0,
        parent_anchor=None,
        edge_description=None,
        page_idx=None,
    )
    sections.insert(0, root_section)

    # Ensure top-level sections have root as parent
    for s in sections:
        if s.level == 1 and s.parent_anchor is None:
            s.parent_anchor = root_anchor
            if not s.edge_description:
                s.edge_description = ""

    return sections


