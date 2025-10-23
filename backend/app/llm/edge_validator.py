"""
Edge Validator: Use LLM to validate and correct parent-child relationships in knowledge graph
"""
import json
import re
from typing import List, Dict, Any, Optional
from ..config import settings
from openai import OpenAI


def validate_and_correct_edges(sections: List[Any], md_text: str) -> List[Any]:
    """Use LLM to validate and correct edge connections based on markdown content
    
    Args:
        sections: List of ParsedSection objects with current parent_anchor
        md_text: Original markdown text for context
        
    Returns:
        List of ParsedSection objects with corrected parent_anchor
    """
    if not settings.OPENAI_API_KEY or not sections or len(sections) < 3:
        return sections
    
    print("🔍 Phase 7: 使用LLM验证和修正边连接...")
    
    try:
        # Build node info with content for LLM
        node_info = []
        anchor_to_idx = {}
        
        for idx, sec in enumerate(sections):
            if sec.level == 0:  # Skip root
                anchor_to_idx[sec.anchor] = idx
                continue
            
            anchor_to_idx[sec.anchor] = idx
            
            # Find parent title
            parent_title = None
            if sec.parent_anchor:
                parent_sec = next((s for s in sections if s.anchor == sec.parent_anchor), None)
                if parent_sec:
                    parent_title = parent_sec.title
            
            # Prepare content preview (first 200 chars)
            content_preview = (sec.content or "")[:200].strip()
            
            node_info.append({
                "index": idx,
                "title": sec.title,
                "level": sec.level,
                "current_parent": parent_title or "根节点",
                "content_preview": content_preview
            })
        
        # Process all nodes (no limit)
        print(f"  ℹ️ 验证节点数：{len(node_info)}个")
        
        # Call LLM to validate
        client = OpenAI(
            api_key=settings.OPENAI_API_KEY,
            base_url=settings.OPENAI_BASE_URL if settings.OPENAI_BASE_URL else None,
            timeout=600.0  # 10 minutes for large documents
        )
        
        nodes_json = json.dumps(node_info, ensure_ascii=False, indent=2)
        
        prompt = f"""分析以下知识图谱的节点和边连接，验证parent-child关系是否合理。

节点列表（包含标题、当前父节点、内容预览）：
{nodes_json}

请检查每个节点的父节点是否正确。判断依据：
1. 数字编号层级：如"6 胶砂组成" → "61 砂" → "611 总则"
2. 点分层级：如"5 实验室" → "5.2 养护箱" → "5.6 设备"
3. 语义逻辑：根据标题和内容判断归属关系
4. 排除干扰：表格标题（如"表 1"）不应该作为章节父节点

如果发现错误连接，请返回需要修正的列表。例如：
- "5.6 设备"当前连到"表 1 试验筛尺寸"，应该连到"5 实验室和设备"

请以JSON格式返回，只包含需要修正的节点：
{{
  "corrections": [
    {{
      "node_index": 20,
      "node_title": "5.6 设备",
      "current_parent": "表 1 试验筛尺寸",
      "correct_parent": "5 实验室和设备",
      "reason": "5.6应该是5的子节点，表格标题不应作为父节点"
    }}
  ]
}}

如果所有连接都正确，返回：
{{
  "corrections": []
}}

只返回JSON，不要其他说明。"""

        response = client.chat.completions.create(
            model=settings.OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "你是一个专业的知识图谱验证助手，擅长发现和修正节点间的连接错误。"},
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
        corrections = result.get("corrections", [])
        
        if not corrections:
            print("  ✓ 所有边连接验证通过，无需修正")
            return sections
        
        print(f"  🔧 发现 {len(corrections)} 处需要修正的连接：")
        
        # Apply corrections
        corrected_count = 0
        for correction in corrections:
            node_idx = correction.get("node_index")
            correct_parent_title = correction.get("correct_parent")
            reason = correction.get("reason", "")
            
            if node_idx is None or node_idx >= len(sections):
                continue
            
            node = sections[node_idx]
            
            # Find correct parent by title
            correct_parent = next((s for s in sections if s.title == correct_parent_title), None)
            if correct_parent:
                old_parent = next((s for s in sections if s.anchor == node.parent_anchor), None)
                old_parent_title = old_parent.title if old_parent else "根节点"
                
                node.parent_anchor = correct_parent.anchor
                corrected_count += 1
                
                print(f"    ✓ \"{node.title}\" : \"{old_parent_title}\" → \"{correct_parent_title}\"")
                if reason:
                    print(f"      理由: {reason}")
            else:
                print(f"    ❌ 未找到父节点 \"{correct_parent_title}\" for \"{node.title}\"")
        
        print(f"  ✅ 成功修正 {corrected_count} 处连接")
        return sections
        
    except Exception as e:
        print(f"  ⚠️ LLM边连接验证失败: {e}")
        return sections

