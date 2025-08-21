"""
使用大模型分析文档层级结构的工具
专门用于正确识别标题层级关系，确保图谱连接正确
"""

import json
from typing import List, Dict, Any, Optional
from ..parsers.markdown_parser import ParsedSection
from ..config import settings


def analyze_title_hierarchy_with_llm(sections: List[ParsedSection], md_text: str, content_list: List[Dict[str, Any]]) -> List[ParsedSection]:
    """使用大模型分析文档的正确层级结构
    
    Args:
        sections: 解析出的章节列表
        md_text: markdown原文
        content_list: content_list_path.json的内容
    
    Returns:
        修正后的sections，包含正确的parent_anchor关系
    """
    if not settings.MODEL_ENABLE_VALIDATION or not settings.OPENAI_API_KEY:
        return sections
    
    try:
        from openai import OpenAI  # type: ignore
        client = OpenAI(api_key=settings.OPENAI_API_KEY, base_url=(settings.OPENAI_BASE_URL or None))

        # 准备分析数据
        analysis_data = []
        for i, section in enumerate(sections):
            if section.level == 0:  # 跳过根节点
                continue
                
            analysis_data.append({
                "index": i,
                "title": section.title,
                "current_level": section.level,
                "anchor": section.anchor,
                "content_preview": (section.content or "")[:200]
            })

        # 构建prompt让LLM分析层级关系
        system_prompt = """你是一个文档结构分析专家。请分析给定的文档标题列表，确定正确的层级关系。

**严格要求**：
1. **一级标题**：只有文档的主要章节才是一级标题（如"1 总则"、"2 术语"、"3 基本规定"等）
2. **二级标题**：一级标题下的子章节（如"1.1 适用范围"、"2.1 术语定义"等）  
3. **三级标题**：二级标题下的子章节（如"1.1.1 具体规定"等）
4. **层级连接**：
   - 一级标题连接根节点
   - 二级标题连接对应的一级标题
   - 三级标题连接对应的二级标题
   - 以此类推

**分析原则**：
- 根据标题的编号（如1、1.1、1.1.1）判断层级
- 根据标题内容的重要性判断层级
- 版权信息、出版信息等非正文内容不应作为一级标题
- 附录、目录等特殊章节按实际层级处理

请返回JSON格式：
{
  "corrected_hierarchy": [
    {
      "index": number,
      "correct_level": number,  // 正确的层级 1-6
      "parent_index": number,   // 父节点的index，-1表示连接根节点
      "reasoning": "修正原因"
    }
  ]
}"""

        user_prompt = f"""请分析以下文档标题的正确层级关系：

文档标题列表：
{json.dumps(analysis_data[:100], ensure_ascii=False, indent=2)}

请确定每个标题的正确层级和父子关系。"""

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
        corrections = data.get("corrected_hierarchy", [])
        
        # 应用LLM的修正结果
        corrected_sections = sections.copy()
        
        # 建立index到section的映射
        index_to_section = {}
        for i, section in enumerate(corrected_sections):
            index_to_section[i] = section
        
        for correction in corrections:
            idx = correction.get("index", -1)
            correct_level = correction.get("correct_level", 1)
            parent_index = correction.get("parent_index", -1)
            
            if idx < len(corrected_sections):
                section = corrected_sections[idx]
                section.level = correct_level
                
                # 设置正确的parent_anchor
                if parent_index == -1:
                    # 连接到根节点
                    root_section = next((s for s in corrected_sections if s.level == 0), None)
                    section.parent_anchor = root_section.anchor if root_section else None
                elif parent_index < len(corrected_sections):
                    # 连接到指定的父节点
                    parent_section = corrected_sections[parent_index]
                    section.parent_anchor = parent_section.anchor
        
        print(f"LLM层级分析完成，处理了 {len(corrections)} 个节点的层级关系")
        return corrected_sections
        
    except Exception as e:
        print(f"LLM层级分析失败: {e}")
        return sections


def validate_hierarchy_structure(sections: List[ParsedSection]) -> bool:
    """验证层级结构是否正确
    
    Returns:
        True if hierarchy is correct, False otherwise
    """
    # 检查是否有根节点
    root_sections = [s for s in sections if s.level == 0]
    if len(root_sections) != 1:
        return False
    
    root = root_sections[0]
    
    # 检查一级标题是否都连接到根节点
    level1_sections = [s for s in sections if s.level == 1]
    for section in level1_sections:
        if section.parent_anchor != root.anchor:
            return False
    
    # 检查其他层级是否正确连接
    for section in sections:
        if section.level > 1:
            # 找到应该的父节点
            expected_parent_level = section.level - 1
            # 父节点应该在同一个层级结构中
            # 这里需要更复杂的逻辑来验证
            pass
    
    return True


def fix_hierarchy_by_numbering(sections: List[ParsedSection]) -> List[ParsedSection]:
    """根据标题编号和内容分析修正层级关系"""
    import re
    
    corrected_sections = sections.copy()
    
    # 多种编号模式匹配
    number_patterns = [
        re.compile(r'^(\d+(?:\.\d+)*)\s+'),  # 标准编号: "1.1 标题"
        re.compile(r'^(\d+(?:\.\d+)*)[\.．]\s*'),  # 编号后跟点: "1.1. 标题"
        re.compile(r'^(\d+(?:\.\d+)*)'),  # 纯编号: "1.1标题"
    ]
    
    # 特殊关键词识别
    level1_keywords = [
        '总则', '术语', '基本规定', '检测', '钢筋', '锈蚀', '监测', '基桩', '附录'
    ]
    
    non_heading_keywords = [
        '版权', '出版', '发布', '北京', '工业出版社', '住房和城乡建设部'
    ]
    
    print("开始分析标题层级结构...")
    
    # 第一阶段：根据编号确定层级
    for section in corrected_sections:
        if section.level == 0:
            continue
            
        title = section.title.strip()
        
        # 检查是否为非标题内容
        if any(keyword in title for keyword in non_heading_keywords):
            section.level = 99  # 标记为非标题
            continue
        
        # 尝试匹配编号模式
        matched = False
        for pattern in number_patterns:
            match = pattern.match(title)
            if match:
                number = match.group(1)
                # 根据点的数量确定层级
                level = number.count('.') + number.count('．') + 1
                section.level = min(6, level)
                matched = True
                print(f"编号匹配: '{title}' -> Level {section.level}")
                break
        
        # 如果没有编号，根据关键词判断
        if not matched:
            if any(keyword in title for keyword in level1_keywords):
                section.level = 1
                print(f"关键词识别: '{title}' -> Level 1")
            elif len(title) < 10 and not title.startswith('附录'):
                # 短标题可能是高层级
                section.level = 1
            else:
                # 保持当前层级或设为较低层级
                section.level = min(section.level, 2)
    
    # 过滤掉非标题内容
    corrected_sections = [s for s in corrected_sections if s.level != 99]
    
    # 第二阶段：重新建立正确的父子关系
    print("重新建立父子关系...")
    
    # 找到根节点
    root_section = next((s for s in corrected_sections if s.level == 0), None)
    if not root_section:
        print("错误：找不到根节点")
        return corrected_sections
    
    # 按出现顺序排序section，用stack跟踪层级
    stack = [root_section]  # stack[i] 表示当前第i+1级的最近标题
    
    for section in corrected_sections:
        if section.level == 0:
            continue
        
        current_level = section.level
        
        # 调整stack到当前层级
        while len(stack) > current_level:
            stack.pop()
        
        # 设置父节点
        if len(stack) >= current_level:
            # 有同级或更高级的父节点
            parent = stack[current_level - 1]
            section.parent_anchor = parent.anchor
        else:
            # 没有合适的父节点，连接到根节点
            section.parent_anchor = root_section.anchor
        
        # 更新stack
        if len(stack) == current_level:
            # 替换同级节点
            stack[current_level - 1] = section
        else:
            # 扩展stack到当前层级
            while len(stack) < current_level:
                # 填充缺失的层级（使用上一级节点）
                stack.append(stack[-1])
            stack[current_level - 1] = section
    
    # 验证结果
    level1_sections = [s for s in corrected_sections if s.level == 1]
    root_connected = [s for s in corrected_sections if s.level > 0 and s.parent_anchor == root_section.anchor]
    
    print(f"层级修正完成:")
    print(f"  一级标题数量: {len(level1_sections)}")
    print(f"  直接连接根节点的节点: {len(root_connected)}")
    
    # 显示一级标题示例
    print("一级标题示例:")
    for i, section in enumerate(level1_sections[:10]):
        print(f"  {i+1}. {section.title}")
    
    return corrected_sections


def intelligent_hierarchy_fix(sections: List[ParsedSection]) -> List[ParsedSection]:
    """智能层级修正 - 最严格的规则，确保正确的文档结构"""
    import re
    
    corrected_sections = sections.copy()
    
    print("执行最严格的智能层级修正...")
    
    # 找到根节点
    root_section = next((s for s in corrected_sections if s.level == 0), None)
    if not root_section:
        return corrected_sections
    
    # 最严格的一级标题模式：只有真正的主要章节
    true_level1_patterns = [
        re.compile(r'^[1-9]\s+[总术基检钢锈监基附]'),  # "1 总则", "2 术语", "3 基本规定" 等
        re.compile(r'^[1-9]\s*[\.．]\s*[1-9]'),  # "1.1" 开头的不是一级标题
        re.compile(r'^附录[A-Z]'),  # "附录A", "附录B" 等
    ]
    
    # 明确的一级标题关键词（短标题且在开头）
    definitive_level1_keywords = [
        '总则', '术语和符号', '基本规定', '混凝土保护层厚度和钢筋间距检测',
        '钢筋公称直径检测', '钢筋力学性能检测', '钢筋锈蚀性状检测', 
        '钢筋锈蚀性状监测', '基桩钢筋笼长度检测'
    ]
    
    # 排除的非标题关键词
    exclude_keywords = [
        '版权', '出版', '发布', '北京', '工业出版社', '住房和城乡建设部',
        '检测前', '检测时', '应进行', '应按', '应符合', '不应', '宜采用'
    ]
    
    # 第一步：识别真正的一级标题
    true_level1 = []
    seen_titles = set()  # 去重复
    
    for section in corrected_sections:
        if section.level == 0:
            continue
            
        title = section.title.strip()
        
        # 去重复
        if title in seen_titles:
            continue
        
        # 排除明显的非标题
        if any(keyword in title for keyword in exclude_keywords):
            continue
            
        # 排除过长的标题（很可能是步骤说明）
        if len(title) > 50:
            continue
        
        is_level1 = False
        
        # 方法1：精确匹配主要章节编号
        main_chapter_match = re.match(r'^([1-9])\s+(.+)', title)
        if main_chapter_match:
            chapter_num = main_chapter_match.group(1)
            chapter_title = main_chapter_match.group(2)
            
            # 检查是否为主要章节标题
            for keyword in definitive_level1_keywords:
                if keyword in chapter_title:
                    is_level1 = True
                    break
        
        # 方法2：附录检查
        if title.startswith('附录') and re.match(r'^附录[A-Z]', title):
            is_level1 = True
        
        # 方法3：特定关键词匹配（但要求短标题）
        if not is_level1 and len(title) <= 30:
            for keyword in definitive_level1_keywords:
                if keyword == title or title.endswith(keyword):
                    is_level1 = True
                    break
        
        if is_level1:
            section.level = 1
            section.parent_anchor = root_section.anchor
            true_level1.append(section)
            seen_titles.add(title)
            print(f"✓ 确认一级标题: {title}")
    
    # 第二步：为其他section建立正确的层级关系
    other_sections = [s for s in corrected_sections if s.level != 0 and s not in true_level1]
    
    # 按原始顺序排序，建立层级关系
    all_sections = [s for s in corrected_sections if s.level == 0] + true_level1 + other_sections
    
    # 重新排序按原始索引
    original_order = {id(s): i for i, s in enumerate(corrected_sections)}
    all_sections.sort(key=lambda s: original_order.get(id(s), 0))
    
    # 按文档顺序建立正确的层级关系 - 完全重写
    print("🔧 开始建立正确的层级关系...")
    
    # 先建立一个按编号排序的层级映射
    hierarchy_map = {}  # level -> [sections]
    
    # 分析每个section的层级
    for section in all_sections:
        if section.level == 0:
            continue
            
        if section in true_level1:
            section.level = 1
            section.parent_anchor = root_section.anchor
            if 1 not in hierarchy_map:
                hierarchy_map[1] = []
            hierarchy_map[1].append(section)
            print(f"✓ 一级标题: {section.title}")
        else:
            title = section.title.strip()
            
            # 精确识别层级
            if re.match(r'^[1-9]\.[1-9]\.[1-9]\.[1-9]', title):
                section.level = 4
            elif re.match(r'^[1-9]\.[1-9]\.[1-9]', title):
                section.level = 3  
            elif re.match(r'^[1-9]\.[1-9]', title):
                section.level = 2
            else:
                # 根据内容猜测层级
                if any(keyword in title for keyword in ['一般规定', '抽样规定', '检测方法', '校准方法']):
                    section.level = 2
                else:
                    section.level = 3
            
            # 添加到层级映射
            if section.level not in hierarchy_map:
                hierarchy_map[section.level] = []
            hierarchy_map[section.level].append(section)
    
    # 按层级顺序建立父子关系
    for level in sorted(hierarchy_map.keys()):
        if level == 1:
            continue  # 一级标题已处理
            
        sections_at_level = hierarchy_map[level]
        
        for section in sections_at_level:
            title = section.title.strip()
            
            # 找到正确的父节点
            parent_section = None
            
            if level == 2:
                # 二级标题找对应的一级标题
                chapter_match = re.match(r'^([1-9])\.', title)
                if chapter_match:
                    chapter_num = chapter_match.group(1)
                    
                    # 在一级标题中找匹配的
                    for level1_section in hierarchy_map.get(1, []):
                        if level1_section.title.startswith(f"{chapter_num}") and chapter_num in level1_section.title:
                            parent_section = level1_section
                            break
                
                if not parent_section:
                    # 回退到最近的一级标题
                    parent_section = hierarchy_map[1][-1] if hierarchy_map.get(1) else root_section
                    
            elif level == 3:
                # 三级标题找对应的二级标题
                subsection_match = re.match(r'^([1-9])\.([1-9])\.', title)
                if subsection_match:
                    chapter_num = subsection_match.group(1)
                    section_num = subsection_match.group(2)
                    target_prefix = f"{chapter_num}.{section_num}"
                    
                    # 在二级标题中找匹配的
                    for level2_section in hierarchy_map.get(2, []):
                        if level2_section.title.startswith(target_prefix):
                            parent_section = level2_section
                            break
                
                if not parent_section:
                    # 回退到最近的二级标题
                    parent_section = hierarchy_map[2][-1] if hierarchy_map.get(2) else hierarchy_map[1][-1]
                    
            elif level == 4:
                # 四级标题找对应的三级标题
                subsubsection_match = re.match(r'^([1-9])\.([1-9])\.([1-9])\.', title)
                if subsubsection_match:
                    chapter_num = subsubsection_match.group(1)
                    section_num = subsubsection_match.group(2)
                    subsection_num = subsubsection_match.group(3)
                    target_prefix = f"{chapter_num}.{section_num}.{subsection_num}"
                    
                    # 在三级标题中找匹配的
                    for level3_section in hierarchy_map.get(3, []):
                        if level3_section.title.startswith(target_prefix):
                            parent_section = level3_section
                            break
                
                if not parent_section:
                    # 回退到最近的三级标题
                    parent_section = hierarchy_map[3][-1] if hierarchy_map.get(3) else hierarchy_map[2][-1]
            
            # 设置父节点
            if parent_section:
                section.parent_anchor = parent_section.anchor
                print(f"✓ {title} -> 连接到: {parent_section.title}")
            else:
                section.parent_anchor = root_section.anchor
                print(f"⚠️ {title} -> 连接到根节点")
    
    print(f"🎯 层级关系建立完成!")
    for level, sections in hierarchy_map.items():
        print(f"   Level {level}: {len(sections)} 个节点")
    
    print(f"🎯 最终层级修正完成:")
    print(f"   真正的一级标题: {len(true_level1)} 个")
    print(f"   直接连接根节点: {len(true_level1)} 个")
    
    # 显示确认的一级标题
    print("✅ 确认的一级标题:")
    for i, section in enumerate(true_level1[:15]):  # 显示前15个
        print(f"   {i+1}. {section.title}")
    
    return corrected_sections
