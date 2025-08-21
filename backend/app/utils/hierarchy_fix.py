"""
简化的层级修正工具，确保正确的文档结构
独立工具，不依赖复杂的LLM增强功能
"""

import re
from typing import List
from ..parsers.markdown_parser import ParsedSection


def fix_document_hierarchy(sections: List[ParsedSection]) -> List[ParsedSection]:
    """修正文档层级结构，确保正确的父子关系
    
    核心规则：
    - 只有真正的主要章节才是一级标题
    - 一级标题连接根节点
    - 二级标题连接一级标题
    - 三级标题连接二级标题
    
    Args:
        sections: 原始解析的章节列表
        
    Returns:
        修正后的章节列表
    """
    if not sections:
        return sections
    
    corrected_sections = sections.copy()
    
    print("🔧 开始修正文档层级结构...")
    
    # 找到根节点
    root_section = None
    for section in corrected_sections:
        if section.level == 0:
            root_section = section
            break
    
    if not root_section:
        print("❌ 错误：找不到根节点")
        return corrected_sections
    
    # 识别真正的一级标题
    true_level1_titles = [
        '总则', '术语和符号', '基本规定', 
        '混凝土保护层厚度和钢筋间距检测',
        '钢筋公称直径检测', '钢筋力学性能检测', 
        '钢筋锈蚀性状检测', '钢筋锈蚀性状监测',
        '基桩钢筋笼长度检测'
    ]
    
    # 排除的非标题关键词
    exclude_keywords = [
        '版权', '出版', '发布', '北京', '工业出版社', 
        '住房和城乡建设部', '应进行', '应按', '应符合'
    ]
    
    confirmed_level1 = []
    other_sections = []
    
    for section in corrected_sections:
        if section.level == 0:
            continue
            
        title = section.title.strip()
        
        # 排除明显的非标题
        if any(keyword in title for keyword in exclude_keywords):
            section.level = 2  # 降级为二级
            other_sections.append(section)
            continue
        
        # 排除过长的标题
        if len(title) > 60:
            section.level = 2
            other_sections.append(section)
            continue
        
        is_main_chapter = False
        
        # 方法1：检查编号模式 "数字 + 空格 + 关键词"
        main_chapter_match = re.match(r'^([1-9])\s+(.+)', title)
        if main_chapter_match:
            chapter_num = main_chapter_match.group(1)
            chapter_content = main_chapter_match.group(2)
            
            # 检查是否为主要章节
            for keyword in true_level1_titles:
                if keyword in chapter_content:
                    is_main_chapter = True
                    break
        
        # 方法2：检查附录
        if title.startswith('附录') and re.match(r'^附录[A-Z]', title):
            is_main_chapter = True
        
        # 方法3：直接匹配关键词（短标题）
        if not is_main_chapter and len(title) <= 25:
            for keyword in true_level1_titles:
                if title == keyword or title.endswith(keyword):
                    is_main_chapter = True
                    break
        
        if is_main_chapter:
            section.level = 1
            section.parent_anchor = root_section.anchor
            confirmed_level1.append(section)
            print(f"✓ 确认一级标题: {title}")
        else:
            other_sections.append(section)
    
    # 为其他章节建立正确的层级关系：基于编号代码解析的父子映射
    def parse_code(title: str) -> list:
        t = title.strip()
        # 形如 4.2.3
        m = re.match(r'^(\d+)(?:[\.．](\d+))*', t)
        if m and m.group(1):
            parts = [int(m.group(1))]
            rest = t[len(m.group(1)) :]
            for mm in re.finditer(r'[\.．](\d+)', rest):
                parts.append(int(mm.group(1)))
            return parts
        # 形如 51混凝土… -> 5.1（仅在前面已存在顶级5时生效）
        m2 = re.match(r'^([1-9])([0-9])(?![\d\.])', t)
        if m2:
            return [int(m2.group(1)), int(m2.group(2))]
        return []

    all_sections = [root_section] + confirmed_level1 + other_sections
    original_order = {id(s): i for i, s in enumerate(corrected_sections)}
    all_sections.sort(key=lambda s: original_order.get(id(s), 999))

    # 建立代码索引（按出现顺序）
    code_map = {}
    seen_top: set = set()
    for s in all_sections:
        if s.level == 0:
            continue
        code = parse_code(s.title)
        if code:
            code_map.setdefault(tuple(code), s)
            if len(code) == 1:
                seen_top.add(code[0])

    # 应用层级
    for s in all_sections:
        if s.level == 0:
            continue
        code = parse_code(s.title)
        if code:
            if len(code) == 1:
                s.level = 1
                s.parent_anchor = root_section.anchor
            else:
                # 如果是 51 这种隐式形式，确保存在对应的顶级
                if len(code) == 2 and (code[0] not in seen_top):
                    # 当未见到顶级时，退化为二级接近似的最后一个一级或根
                    s.level = 2
                    # 找最近的同章开头父：略过，直接挂最近的已确认一级
                    parents = [x for x in all_sections if x.level == 1]
                    s.parent_anchor = parents[-1].anchor if parents else root_section.anchor
                else:
                    s.level = min(6, len(code))
                    parent_code = tuple(code[:-1])
                    parent = code_map.get(parent_code)
                    if parent is None:
                        # 后备：挂到对应的顶级
                        parent_top = code_map.get((code[0],))
                        s.parent_anchor = parent_top.anchor if parent_top else root_section.anchor
                    else:
                        s.parent_anchor = parent.anchor
        else:
            # 无编号的：维持原有推断（默认二级，挂最近一级）
            s.level = 2 if s not in confirmed_level1 else 1
            if s.level == 1:
                s.parent_anchor = root_section.anchor
            else:
                # 找最近的一级标题
                parents = [x for x in all_sections if x.level == 1 and original_order[id(x)] < original_order[id(s)]]
                s.parent_anchor = parents[-1].anchor if parents else root_section.anchor
    
    # 基于编号纠偏父子关系：确保 x.y.z 节点挂到 x.y
    number_re = re.compile(r'^(\d+(?:\.\d+)+)\s*')
    level2_re = re.compile(r'^(\d+)\.(\d+)\b')
    # 建立 level2 编号 -> 节点 键，如 "4.2" -> section
    level2_map = {}
    for sec in corrected_sections:
        if sec.level >= 2 and sec.title:
            m2 = level2_re.match(sec.title.strip())
            if m2:
                key = f"{m2.group(1)}.{m2.group(2)}"
                # 仅记录确认为二级或以上的节点
                if sec.level == 2:
                    level2_map[key] = sec
    # 遍历三级及以上，若前缀存在对应的二级节点，则强制纠正父节点
    for sec in corrected_sections:
        if sec.level >= 3 and sec.title:
            m = number_re.match(sec.title.strip())
            if not m:
                continue
            parts = m.group(1).split('.')
            if len(parts) >= 2:
                parent_key = '.'.join(parts[:2])
                parent_sec = level2_map.get(parent_key)
                if parent_sec and sec.parent_anchor != parent_sec.anchor:
                    sec.parent_anchor = parent_sec.anchor

    # 统计结果
    level_stats = {}
    for section in corrected_sections:
        level = section.level
        level_stats[level] = level_stats.get(level, 0) + 1
    
    print(f"🎯 层级修正完成:")
    print(f"   根节点: {level_stats.get(0, 0)} 个")
    print(f"   一级标题: {level_stats.get(1, 0)} 个")
    print(f"   二级标题: {level_stats.get(2, 0)} 个")
    print(f"   三级标题: {level_stats.get(3, 0)} 个")
    
    print(f"✅ 确认的一级标题 ({len(confirmed_level1)} 个):")
    for i, section in enumerate(confirmed_level1):
        print(f"   {i+1}. {section.title}")
    
    return corrected_sections
