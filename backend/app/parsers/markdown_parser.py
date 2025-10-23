import re
import json
from dataclasses import dataclass
from typing import List, Optional, Dict, Any
from ..utils.anchors import slugify_title
from ..config import settings
from openai import OpenAI


def _infer_semantic_level(title: str) -> int:
    """Infer heading level from title content based on numbering patterns
    
    Supports multiple numbering systems:
    1. Chapter/Section format: 第一章、第二节
    2. Dotted decimal: 1.1、1.1.1、1.1.1.1
    3. Compact digits: 1→11→111→1111 (like 6→61→611)
    
    Returns:
        0: No semantic level detected (use markdown level)
        1: Chapter level (第一章、1 范围、附录A、6 胶砂组成)
        2: Section level (第一节、1.1、5.2、61 砂)
        3: Sub-section level (1.1.1、611 总则、562 搅拌机)
        4: Sub-sub-section level (1.1.1.1、5641 振实台)
    """
    title = title.strip()
    
    # Empty title
    if not title:
        return 0
    
    # Check for dotted decimal format first (e.g., "1.1.1.1", "5.6", "10.2")
    dotted_match = re.match(r'^(\d+(?:\.\d+)*)\s+', title)
    if dotted_match:
        dotted_num = dotted_match.group(1)
        dot_count = dotted_num.count('.')
        if dot_count == 0:
            # Single number like "1 ", "5 ", "12 " - Level 1
            return 1
        elif dot_count == 1:
            # Two-level like "1.1", "5.2" - Level 2
            return 2
        elif dot_count == 2:
            # Three-level like "1.1.1", "5.6.2" - Level 3
            return 3
        elif dot_count >= 3:
            # Four+ level like "1.1.1.1" - Level 4
            return 4
    
    # Check for Chinese chapter/section format
    if re.match(r'^第[一二三四五六七八九十百千万\d]+章\s', title):
        return 1
    if re.match(r'^第[一二三四五六七八九十百千万\d]+节\s', title):
        return 2
    
    # Check for appendix format
    if re.match(r'^附录[A-Z]\s', title):
        return 1
    
    # Check for compact digit format (e.g., "61", "611", "5641")
    # This handles numbering like: 6 → 61 → 611 → 6111
    compact_match = re.match(r'^(\d+)\s+', title)
    if compact_match:
        num_str = compact_match.group(1)
        digit_count = len(num_str)
        
        if digit_count == 1:
            # Single digit: "1 ", "6 " → Level 1
            return 1
        elif digit_count == 2:
            # Two digits: need to differentiate between "12 " (chapter) vs "61 " (subsection)
            # Numbers 1-20 are typically chapters (Level 1)
            # Numbers 21+ are typically subsections (Level 2)
            num_val = int(num_str)
            if num_val <= 20:
                return 1  # "12 中国ISO标准砂" → Level 1
            else:
                return 2  # "61 砂" → Level 2
        elif digit_count == 3:
            # Three digits: "611 ", "562 " → Level 3
            return 3
        elif digit_count == 4:
            # Four digits: "5641 ", "6111 " → Level 4
            return 4
        elif digit_count >= 5:
            # Five+ digits: treat as Level 4 (max supported)
            return 4
    
    # No semantic level detected
    return 0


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


def _analyze_heading_hierarchy_with_llm(headings: List[str]) -> Dict[str, Dict[str, Any]]:
    """Use LLM to analyze heading hierarchy and parent-child relationships
    
    Args:
        headings: List of heading titles in document order
        
    Returns:
        Dict mapping heading title to {level: int, parent_index: int or None}
        parent_index is the index in the headings list, or None for top-level
    """
    if not settings.OPENAI_API_KEY or not headings:
        return {}
    
    # Try LLM with retry
    max_retries = 2
    for attempt in range(max_retries):
        try:
            client = OpenAI(
                api_key=settings.OPENAI_API_KEY,
                base_url=settings.OPENAI_BASE_URL if settings.OPENAI_BASE_URL else None,
                timeout=600.0  # 10 minutes for large documents
            )
            
            # Build prompt with all headings
            headings_text = "\n".join([f"{i+1}. {h}" for i, h in enumerate(headings)])
            
            prompt = f"""分析以下markdown文档的标题层级结构，判断每个标题的层级（level）和父标题。

标题列表（按文档顺序）：
{headings_text}

请分析标题的编号规则和语义，确定它们的父子关系。例如：
- "6 胶砂组成" 是一级标题（level=1），父标题为根节点
- "61 砂" 是二级标题（level=2），父标题是 "6 胶砂组成"（编号61的前缀6对应）
- "611 总则" 是三级标题（level=3），父标题是 "61 砂"（编号611的前缀61对应）
- "5.2 养护箱" 是二级标题（level=2），父标题是 "5 实验室和设备"（5.2的整数部分是5）
- "5.6.1 总体要求" 是三级标题（level=3），父标题是 "5.6 设备"

注意：
1. 不要把正文中的序号（如"1、2、3"或"第一条、第二条"）识别为标题
2. level范围是1-4，1是最顶层
3. 如果标题没有明显的父标题，parent_index应该为null（表示连接到文档根节点）

请以JSON格式返回，格式如下：
{{
  "hierarchy": [
    {{"index": 1, "title": "标题1", "level": 1, "parent_index": null}},
    {{"index": 2, "title": "标题2", "level": 2, "parent_index": 1}},
    ...
  ]
}}

只返回JSON，不要其他说明文字。"""

            response = client.chat.completions.create(
                model=settings.OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "你是一个专业的文档结构分析助手，擅长分析markdown文档的层级结构。"},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            
            result_text = response.choices[0].message.content.strip()
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', result_text, re.DOTALL)
            if json_match:
                result_text = json_match.group(0)
            
            result = json.loads(result_text)
            
            # Convert to dict mapping title to {level, parent_index}
            hierarchy_dict = {}
            for item in result.get("hierarchy", []):
                title = item.get("title", "")
                if title:
                    hierarchy_dict[title] = {
                        "level": item.get("level", 1),
                        "parent_index": item.get("parent_index")
                    }
            
            print(f"✓ LLM成功分析了 {len(hierarchy_dict)} 个标题的层级关系")
            return hierarchy_dict
            
        except Exception as e:
            if attempt < max_retries - 1:
                print(f"⚠️ LLM调用失败 (尝试 {attempt+1}/{max_retries}): {e}")
                continue
            else:
                print(f"⚠️ LLM层级分析失败，使用规则推断: {e}")
                return {}
    
    return {}


def _extract_number_prefix(title: str) -> Optional[str]:
    """Extract numeric prefix from title for hierarchy inference
    
    Examples:
        "6 胶砂组成" → "6"
        "61 砂" → "61"
        "611 总则" → "611"
        "5.2 养护箱" → "5.2"
        "5.6.1 总体要求" → "5.6.1"
    """
    # Try dotted decimal first
    dotted_match = re.match(r'^(\d+(?:\.\d+)*)\s+', title)
    if dotted_match:
        return dotted_match.group(1)
    
    # Try compact digits
    compact_match = re.match(r'^(\d+)\s+', title)
    if compact_match:
        return compact_match.group(1)
    
    return None


def _infer_hierarchy_by_rules(headings: List[tuple]) -> Dict[str, Dict[str, Any]]:
    """Fallback: infer hierarchy using number prefix rules when LLM fails
    
    Args:
        headings: List of (idx, markdown_level, title, number_prefix)
        
    Returns:
        Dict mapping heading title to {level: int, parent_index: int or None}
    """
    print("📐 使用规则推断标题层级...")
    
    hierarchy_dict = {}
    
    for i, (idx, markdown_level, title, number_prefix) in enumerate(headings):
        if not number_prefix:
            # No number prefix, use markdown level
            hierarchy_dict[title] = {"level": markdown_level, "parent_index": None}
            continue
        
        # Determine level and parent by number prefix pattern
        if '.' in number_prefix:
            # Dotted decimal: "5.2" → level by dot count
            parts = number_prefix.split('.')
            level = len(parts)
            
            # Find parent: look for prefix match
            parent_idx = None
            if level > 1:
                parent_prefix = '.'.join(parts[:-1])
                for j in range(i - 1, -1, -1):
                    if headings[j][3] == parent_prefix:
                        parent_idx = j + 1  # 1-based
                        break
            
            hierarchy_dict[title] = {"level": level, "parent_index": parent_idx}
        
        else:
            # Compact digits: "611" → level by digit count
            digit_len = len(number_prefix)
            
            if digit_len == 1:
                level = 1
                parent_idx = None
            elif digit_len == 2:
                # Two digits: check if <=20 (chapter) or >20 (subsection)
                num_val = int(number_prefix)
                if num_val <= 20:
                    level = 1
                    parent_idx = None
                else:
                    # Find parent: first digit as prefix
                    level = 2
                    parent_prefix = number_prefix[0]
                    parent_idx = None
                    for j in range(i - 1, -1, -1):
                        if headings[j][3] == parent_prefix:
                            parent_idx = j + 1
                            break
            elif digit_len == 3:
                # Three digits: level 3, find 2-digit parent
                level = 3
                parent_prefix = number_prefix[:2]
                parent_idx = None
                for j in range(i - 1, -1, -1):
                    if headings[j][3] == parent_prefix:
                        parent_idx = j + 1
                        break
            elif digit_len >= 4:
                # Four+ digits: level 4, find 3-digit parent
                level = 4
                parent_prefix = number_prefix[:3]
                parent_idx = None
                for j in range(i - 1, -1, -1):
                    if headings[j][3] == parent_prefix:
                        parent_idx = j + 1
                        break
            else:
                level = 1
                parent_idx = None
            
            hierarchy_dict[title] = {"level": level, "parent_index": parent_idx}
    
    print(f"✓ 规则推断完成：{len(hierarchy_dict)} 个标题")
    return hierarchy_dict


def parse_markdown_document(text: str, file_name: str) -> List[ParsedSection]:
    lines = text.splitlines()
    # Only recognize standard markdown headings (# prefix)
    heading_re = re.compile(r"^(#{1,6})\s+(.*)")

    headings = []  # (line_idx, markdown_level, title, number_prefix)
    for idx, line in enumerate(lines):
        m = heading_re.match(line)
        if m:
            markdown_level = len(m.group(1))
            title = m.group(2).strip()
            number_prefix = _extract_number_prefix(title)
            
            headings.append((idx, markdown_level, title, number_prefix))
            continue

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

    # Try LLM first, fallback to rules if LLM fails
    heading_titles = [h[2] for h in headings]  # Extract titles
    llm_hierarchy = _analyze_heading_hierarchy_with_llm(heading_titles)
    
    # If LLM failed, use rule-based inference
    if not llm_hierarchy:
        llm_hierarchy = _infer_hierarchy_by_rules(headings)
    
    # Build sections with analyzed hierarchy
    for i, (idx, markdown_level, title, number_prefix) in enumerate(headings):
        start = idx + 1
        end = (headings[i + 1][0] - 1) if i + 1 < len(headings) else (len(lines) - 1)
        anchor_base = slugify_title(title)
        anchor = f"{anchor_base}-{i}"
        
        # Collect all content lines between this heading and the next
        content_lines = []
        for line_idx in range(start, end + 1):
            line = lines[line_idx].strip()
            if line:  # Only include non-empty lines
                content_lines.append(line)
        
        content = "\n".join(content_lines)

        # Get level and parent from LLM analysis
        if title in llm_hierarchy:
            level = llm_hierarchy[title]["level"]
            parent_index = llm_hierarchy[title]["parent_index"]
            # parent_index is 1-based in LLM response, convert to 0-based
            if parent_index is not None:
                parent_idx = parent_index - 1
                parent_anchor = sections[parent_idx].anchor if 0 <= parent_idx < len(sections) else None
            else:
                parent_anchor = None  # Will connect to root later
        else:
            # Fallback: use markdown level if LLM didn't analyze this heading
            level = markdown_level
            parent_anchor = None

        # Edge description: use first paragraph of content or title
        edge_description = None
        if content:
            paragraphs = [p.strip() for p in content.split("\n\n") if p.strip()]
            edge_description = paragraphs[0][:200] if paragraphs else title

        section = ParsedSection(
            title=title,
            level=level,
            anchor=anchor,
            content=content,
            start_line=start,
            end_line=end,
            parent_anchor=parent_anchor,
            edge_description=edge_description,
            is_node=True,  # All markdown headings are nodes
        )
        sections.append(section)

    # Prepend a synthetic root representing the document filename (without extension)
    doc_title = file_name.replace('.md', '').replace('.markdown', '')
    root_anchor = slugify_title(doc_title) + "-root"
    
    # Collect content before first heading as root content
    root_content_lines = []
    if headings:
        first_heading_idx = headings[0][0]
        for line_idx in range(0, first_heading_idx):
            line = lines[line_idx].strip()
            if line:
                root_content_lines.append(line)
    
    root_section = ParsedSection(
        title=doc_title,
        level=0,
        anchor=root_anchor,
        content="\n".join(root_content_lines),
        start_line=0,
        end_line=len(lines) - 1,
        parent_anchor=None,
        edge_description=None,
        is_node=True,  # Root is always a node
    )
    sections.insert(0, root_section)

    # Connect first-level headings to root via edges
    for s in sections[1:]:  # Skip root itself
        if s.level == 1 and s.parent_anchor is None:
            s.parent_anchor = root_anchor
            s.edge_description = s.content[:200] if s.content else s.title

    return sections


