"""
智能内容合并器 - 使用大模型识别和合并编号列表项到父节点
确保正确的page_refs和邻节点信息
"""

import json
import re
from typing import List, Dict, Any, Optional, Tuple
from ..parsers.markdown_parser import ParsedSection
from ..config import settings


def merge_enumerated_items_with_llm(sections: List[ParsedSection], content_list: List[Dict[str, Any]]) -> List[ParsedSection]:
    """使用大模型识别编号列表项并合并到父节点
    
    Args:
        sections: 解析出的章节列表
        content_list: content_list_path.json的内容
    
    Returns:
        合并后的sections，编号列表项已合并到父节点的描述中
    """
    if not settings.MODEL_ENABLE_VALIDATION or not settings.OPENAI_API_KEY:
        return apply_fallback_merge(sections, content_list)
    
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        # 分析需要合并的内容
        merge_analysis = prepare_merge_analysis(sections, content_list)
        
        system_prompt = """你是一个文档结构优化专家。请分析给定的文档片段，识别哪些编号列表项应该合并到其父节点的描述中。

**合并规则**：
1. **编号列表项**：以数字编号开头的短句（如"1认为相邻钢筋..."、"2无设计图纸时..."）应合并到其上级标题节点
2. **括号编号**：如"（1）"、"（2）"等格式的列表项也应合并
3. **步骤说明**：明显的操作步骤、条件说明等应合并到相关的方法/规定标题下
4. **保留独立性**：真正的子章节标题（如"4.1 检测方法"）应保持独立
5. **内容完整性**：合并时要保持原有的编号格式，确保信息不丢失

**page_refs处理**：
- 合并内容时，父节点的page_refs应包含所有子项的page_idx
- 格式：如果父节点page_idx=10，子项page_idx=[11,12,13]，则父节点page_refs="10-0,11-0,12-0,13-0"

**输出格式**：
```json
{
  "merge_operations": [
    {
      "parent_index": number,    // 父节点在sections中的索引
      "child_indices": [numbers], // 要合并的子节点索引列表
      "merged_description": "string", // 合并后的完整描述内容
      "merged_page_refs": "string",   // 合并后的page_refs
      "reasoning": "合并原因说明"
    }
  ]
}
```

**注意**：只合并明显的编号列表项，保留真正的标题节点结构。"""

        user_prompt = f"""请分析以下文档片段，识别需要合并的编号列表项：

**分析数据**：
{json.dumps(merge_analysis, ensure_ascii=False, indent=2)}

请识别哪些编号列表项应该合并到其父节点，并提供合并后的完整描述。"""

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
        
        # 清理可能的markdown格式和其他干扰字符
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "").strip()
        elif content.startswith("```"):
            content = content.replace("```", "").strip()
            
        # 提取JSON部分（如果有其他文本干扰）
        import re
        json_match = re.search(r'\{.*\}', content, re.DOTALL)
        if json_match:
            content = json_match.group(0)
            
        # 清理可能的转义问题
        content = content.replace('\\n', '\n').replace('\\"', '"')
        
        try:
            data = json.loads(content)
        except json.JSONDecodeError as e:
            print(f"JSON解析失败: {e}")
            print(f"原始内容: {content[:500]}...")
            # 使用fallback方式
            return apply_fallback_merge(sections, content_list)
        merge_operations = data.get("merge_operations", [])
        
        # 执行合并操作
        merged_sections = apply_merge_operations(sections, content_list, merge_operations)
        
        print(f"✅ LLM内容合并完成，执行了 {len(merge_operations)} 个合并操作")
        return merged_sections
        
    except Exception as e:
        print(f"❌ LLM内容合并失败: {e}")
        return apply_fallback_merge(sections, content_list)


def prepare_merge_analysis(sections: List[ParsedSection], content_list: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """准备用于LLM分析的数据"""
    analysis_data = []
    
    # 创建page_idx到content的映射
    content_map = {item.get("page_idx", -1): item for item in content_list}
    
    for i, section in enumerate(sections):
        if section.level == 0:  # 跳过根节点
            continue
        
        # 获取对应的content信息
        page_idx = getattr(section, 'page_idx', None)
        content_info = content_map.get(page_idx, {}) if page_idx is not None else {}
        
        analysis_data.append({
            "index": i,
            "title": section.title,
            "level": section.level,
            "content": (section.content or "")[:300],  # 前300字符
            "page_idx": page_idx,
            "content_from_json": content_info.get("text", ""),
            "parent_anchor": section.parent_anchor,
            "is_numbered_item": is_numbered_item(section.title),
            "is_likely_list_item": is_likely_list_item(section.title, section.content)
        })
    
    return analysis_data[:200]  # 限制数量避免token过多


def is_numbered_item(title: str) -> bool:
    """检查是否为编号列表项（更严格的判断）"""
    title = title.strip()
    
    # 排除明显的标题格式
    if re.match(r'^[1-9]\d*\.\d+', title):  # 如"4.1", "4.5.3"
        return False
    if re.match(r'^[1-9]\d*\s+[总术基检钢锈监基附]', title):  # 如"4 混凝土保护层..."
        return False
    if title.startswith('附录'):
        return False
    if len(title) < 5:  # 太短的可能是标题
        return False
        
    # 严格的编号列表项模式
    patterns = [
        r'^[1-9][、：:)]',      # "1、" 或 "1:" 或 "1)"
        r'^（[1-9]）',           # "（1）"
        r'^\([1-9]\)',         # "(1)"
        r'^[1-9]\s*[认为无当混饰应宜不必可需][^\s]*',  # "1认为..." "2无设计..." 等
        r'^[一二三四五六七八九十]+[、：:.]\s+\S+',   # 中文数字编号
        r'^[1-9](?=[^\d\s])',   # 紧凑样式：数字后直接跟汉字，如"1采用"
    ]
    
    for pattern in patterns:
        if re.match(pattern, title):
            return True
    return False


def is_likely_list_item(title: str, content: str = "") -> bool:
    """判断是否可能为列表项（基于内容特征）"""
    title = title.strip()
    
    # 短标题且以描述性词汇开头
    if len(title) < 50 and any(title.startswith(word) for word in [
        "认为", "无设计", "当有", "混凝土未", "饰面层", "应进行", "宜采用", "不应", "应按"
    ]):
        return True
    
    # 包含明显的条件/操作描述
    if any(keyword in title for keyword in [
        "时，", "应", "宜", "不应", "必须", "可以", "需要", "要求"
    ]):
        return True
    
    return False


def apply_merge_operations(sections: List[ParsedSection], content_list: List[Dict[str, Any]], operations: List[Dict[str, Any]]) -> List[ParsedSection]:
    """执行合并操作"""
    result_sections = []
    merged_indices = set()
    
    # 创建page_idx到content的映射
    content_map = {item.get("page_idx", -1): item for item in content_list}
    
    for operation in operations:
        parent_idx = operation.get("parent_index", -1)
        child_indices = operation.get("child_indices", [])
        merged_description = operation.get("merged_description", "")
        merged_page_refs = operation.get("merged_page_refs", "")
        
        if parent_idx < len(sections) and all(idx < len(sections) for idx in child_indices):
            # 标记子节点为已合并
            merged_indices.update(child_indices)
            
            # 更新父节点
            parent_section = sections[parent_idx]
            parent_section.content = merged_description
            
            # 生成page_refs
            if not merged_page_refs:
                merged_page_refs = generate_page_refs_for_merged_content(
                    parent_section, [sections[idx] for idx in child_indices], content_map
                )
            
            # 设置page_refs属性
            setattr(parent_section, 'page_refs', merged_page_refs)
            
            print(f"✓ 合并: {parent_section.title} <- {[sections[idx].title for idx in child_indices]}")
    
    # 构建最终结果（排除已合并的子节点）
    for i, section in enumerate(sections):
        if i not in merged_indices:
            # 为未合并的节点也生成page_refs
            if not hasattr(section, 'page_refs') or not getattr(section, 'page_refs'):
                page_refs = generate_single_page_refs(section, content_map)
                setattr(section, 'page_refs', page_refs)
            
            result_sections.append(section)
    
    return result_sections


def generate_page_refs_for_merged_content(parent: ParsedSection, children: List[ParsedSection], content_map: Dict[int, Dict[str, Any]]) -> str:
    """为合并内容生成page_refs"""
    page_refs = []
    
    # 添加父节点的page_idx
    parent_page_idx = getattr(parent, 'page_idx', None)
    if parent_page_idx is not None:
        page_refs.append(f"{parent_page_idx}-0")
    
    # 添加子节点的page_idx
    for child in children:
        child_page_idx = getattr(child, 'page_idx', None)
        if child_page_idx is not None:
            page_refs.append(f"{child_page_idx}-0")
    
    return ",".join(page_refs) if page_refs else ""


def generate_single_page_refs(section: ParsedSection, content_map: Dict[int, Dict[str, Any]]) -> str:
    """为单个节点生成page_refs"""
    page_idx = getattr(section, 'page_idx', None)
    if page_idx is not None:
        return f"{page_idx}-0"
    return ""


def apply_fallback_merge(sections: List[ParsedSection], content_list: List[Dict[str, Any]]) -> List[ParsedSection]:
    """fallback：基于规则的合并方式（更保守的策略）"""
    print("🔄 使用保守的规则方式进行内容合并...")
    
    result_sections = []
    i = 0
    content_map = {item.get("page_idx", -1): item for item in content_list}
    
    while i < len(sections):
        current = sections[i]
        
        # 只有在非常明确的情况下才进行合并
        if current.level > 0:
            children_to_merge = []
            j = i + 1
            
            # 查找紧邻的编号列表项（最多合并10个，避免过度合并）
            consecutive_count = 0
            while j < len(sections) and consecutive_count < 10:
                next_section = sections[j]
                
                # 检查是否为明确的编号列表项
                # 当父标题是“说明/用词说明/要求/步骤”等枚举/说明类标题时，更倾向于把编号项并回父节点
                parent_is_enumerative = any(kw in (current.title or '') for kw in ['说明', '用词说明', '用词', '要求', '步骤', '如下', '下列'])
                if (
                    is_numbered_item(next_section.title) and 
                    next_section.level >= current.level and  # 允许同级紧邻编号项并入（针对“1）… 2）…”一串规则）
                    not re.match(r'^[1-9]\d*\.\d+', next_section.title) and  # 排除小节标题
                    (parent_is_enumerative or next_section.level > current.level)
                ):
                    
                    children_to_merge.append(next_section)
                    consecutive_count += 1
                    j += 1
                else:
                    break
            
            # 只有在找到明确的编号列表项时才合并
            if children_to_merge and len(children_to_merge) <= 10:
                # 合并内容
                merged_content = current.content or ""
                if merged_content:
                    merged_content += "\n\n"
                
                for child in children_to_merge:
                    merged_content += f"{child.title}\n"
                    if child.content:
                        merged_content += child.content + "\n"
                
                current.content = merged_content.strip()
                
                # 生成page_refs
                page_refs = generate_page_refs_for_merged_content(current, children_to_merge, content_map)
                setattr(current, 'page_refs', page_refs)
                
                print(f"✓ 保守合并: {current.title} <- {len(children_to_merge)} 个编号项")
                
                # 跳过已合并的子项
                i = j
            else:
                # 为单个节点生成page_refs
                if not hasattr(current, 'page_refs'):
                    page_refs = generate_single_page_refs(current, content_map)
                    setattr(current, 'page_refs', page_refs)
                i += 1
        else:
            # 根节点
            if not hasattr(current, 'page_refs'):
                setattr(current, 'page_refs', "")
            i += 1
        
        result_sections.append(current)
    
    return result_sections


def enhance_nodes_with_neighbor_info(sections: List[ParsedSection]) -> List[ParsedSection]:
    """为节点添加邻节点信息"""
    
    # 构建邻接关系
    children_map = {}  # parent_anchor -> [child_sections]
    parent_map = {}    # section_anchor -> parent_section
    
    for section in sections:
        if section.level == 0:
            continue
        
        parent_anchor = section.parent_anchor
        if parent_anchor:
            if parent_anchor not in children_map:
                children_map[parent_anchor] = []
            children_map[parent_anchor].append(section)
            parent_map[section.anchor] = parent_anchor
    
    # 为每个节点添加邻节点信息
    for section in sections:
        neighbors = []
        
        # 添加父节点
        if section.anchor in parent_map:
            parent_anchor = parent_map[section.anchor]
            neighbors.append(f"parent:{parent_anchor}")
        
        # 添加子节点
        if section.anchor in children_map:
            child_anchors = [child.anchor for child in children_map[section.anchor]]
            neighbors.extend([f"child:{anchor}" for anchor in child_anchors])
        
        # 添加兄弟节点
        if section.parent_anchor and section.parent_anchor in children_map:
            siblings = children_map[section.parent_anchor]
            sibling_anchors = [s.anchor for s in siblings if s.anchor != section.anchor]
            neighbors.extend([f"sibling:{anchor}" for anchor in sibling_anchors])
        
        # 设置邻节点信息
        setattr(section, 'neighbors', ",".join(neighbors))
    
    return sections
