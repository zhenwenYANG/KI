from typing import List, Dict, Any
import json

from ..parsers.markdown_parser import ParsedSection
from ..config import settings


def enhance_nodes_with_llm_context(sections: List[ParsedSection], content_list: List[Dict[str, Any]], md_text: str) -> List[ParsedSection]:
    """Use LLM to analyze and enhance node descriptions based on context.
    
    This function:
    1. Analyzes each node's context from surrounding content
    2. Determines if a node should have description content
    3. Generates appropriate descriptions for nodes that need them
    4. Ensures proper hierarchical relationships
    """
    if not settings.MODEL_ENABLE_VALIDATION or not settings.OPENAI_API_KEY:
        return sections
    
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        # Prepare data for LLM analysis
        node_analysis_data = []
        for i, section in enumerate(sections):
            # Find corresponding content blocks
            related_content = []
            for content_item in content_list:
                content_text = str(content_item.get("text", ""))
                if section.title in content_text or any(word in content_text for word in section.title.split()[:3]):
                    related_content.append({
                        "page_idx": content_item.get("page_idx"),
                        "text": content_text[:200],  # Limit length
                        "text_level": content_item.get("text_level")
                    })
            
            node_analysis_data.append({
                "index": i,
                "title": section.title,
                "level": section.level,
                "current_content": section.content or "",
                "parent_title": sections[i-1].title if i > 0 and section.parent_anchor else None,
                "related_content": related_content[:5],  # Limit to 5 most relevant
                "anchor": section.anchor
            })

        system_prompt = """你是一个知识图谱优化专家。请分析每个节点，并根据以下严格要求优化节点信息：

**核心要求**：
1. **根节点**：必须是markdown文件名，作为整个文档的顶级节点
2. **一级标题**：必须连接到根节点，代表文档的主要章节
3. **子标题层级**：严格按层级连接（二级连一级，三级连二级等）
4. **节点描述**：
   - 如果是标题节点且有实际内容，描述应包含该节点下的正文内容
   - 如果是步骤/列表项，应该合并到父节点的内容中，不作为独立节点
   - 描述中必须包含[page_idx=X]和[page_refs=X-Y]格式的元信息
5. **节点筛选**：
   - 保留：真实的标题、章节、重要概念
   - 合并：步骤、列表项、子条目到父节点
   - 删除：版权信息、页眉页脚、纯装饰性文本

请返回JSON格式：
{
  "optimized_sections": [
    {
      "index": number,
      "action": "keep|merge_to_parent|delete",
      "enhanced_content": "优化后的描述内容（包含page_idx等元信息）",
      "merge_target_index": number, // 如果action是merge_to_parent
      "reasoning": "优化原因"
    }
  ]
}"""

        user_prompt = json.dumps({
            "markdown_filename": sections[0].title if sections else "document",
            "nodes": node_analysis_data[:50]  # Limit to avoid token limits
        }, ensure_ascii=False)

        model = settings.VALIDATION_MODEL or settings.OPENAI_MODEL
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.1,
        )
        
        content = resp.choices[0].message.content or "{}"
        data = json.loads(content)
        optimizations = data.get("optimized_sections", [])
        
        # Apply optimizations
        optimized_sections = []
        merge_content = {}  # index -> additional content to merge
        
        for opt in optimizations:
            idx = opt.get("index", -1)
            action = opt.get("action", "keep")
            enhanced_content = opt.get("enhanced_content", "")
            merge_target = opt.get("merge_target_index", -1)
            
            if 0 <= idx < len(sections):
                section = sections[idx]
                
                if action == "keep":
                    if enhanced_content:
                        section.content = enhanced_content
                    optimized_sections.append(section)
                
                elif action == "merge_to_parent" and 0 <= merge_target < len(sections):
                    # Add content to parent
                    if merge_target not in merge_content:
                        merge_content[merge_target] = []
                    merge_content[merge_target].append(enhanced_content or section.content or section.title)
                
                elif action == "delete":
                    # Skip this section
                    continue
        
        # Apply merged content
        for target_idx, additional_content in merge_content.items():
            if target_idx < len(optimized_sections):
                current_content = optimized_sections[target_idx].content or ""
                merged_content = current_content + "\n\n" + "\n".join(additional_content)
                optimized_sections[target_idx].content = merged_content.strip()
        
        return optimized_sections if optimized_sections else sections
        
    except Exception as e:
        print(f"LLM enhancement failed: {e}")
        return sections


def validate_graph_structure(sections: List[ParsedSection]) -> List[ParsedSection]:
    """Validate and fix the graph structure to ensure proper hierarchy."""
    if not sections:
        return sections
    
    # Ensure we have a root node
    root_sections = [s for s in sections if s.level == 0]
    if not root_sections:
        # Create a root node from the first section
        sections[0].level = 0
        sections[0].parent_anchor = None
    
    # Fix parent-child relationships
    stack = []
    for section in sections:
        # Remove sections that should be at higher level than current stack allows
        while stack and stack[-1].level >= section.level:
            stack.pop()
        
        # Set parent anchor
        if stack:
            section.parent_anchor = stack[-1].anchor
        else:
            section.parent_anchor = None
        
        stack.append(section)
    
    return sections


def generate_page_refs_for_content(content_text: str, content_list: List[Dict[str, Any]]) -> str:
    """Generate appropriate page_idx and page_refs for content based on content_list matching."""
    if not content_text:
        return ""
    
    page_indices = set()
    page_refs = []
    
    # Track page serials for generating refs
    page_serials = {}
    
    for i, item in enumerate(content_list):
        item_text = str(item.get("text", ""))
        page_idx = item.get("page_idx")
        
        # Check if this content item is related to our content
        if any(word in item_text for word in content_text.split()[:10] if len(word) > 2):
            if page_idx is not None:
                page_indices.add(page_idx)
                
                # Generate page_ref
                serial = page_serials.get(page_idx, 0)
                page_serials[page_idx] = serial + 1
                page_refs.append(f"{page_idx}-{serial}")
    
    # Format the metadata
    metadata_lines = []
    if page_indices:
        metadata_lines.append(f"[page_idx={','.join(map(str, sorted(page_indices)))}]")
    if page_refs:
        metadata_lines.append(f"[page_refs={','.join(page_refs)}]")
    
    return "\n".join(metadata_lines)
