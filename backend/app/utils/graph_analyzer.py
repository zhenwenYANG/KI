"""
Knowledge Graph Analysis Utilities
用于分析知识图谱中节点邻接关系的工具函数
"""

import xml.etree.ElementTree as ET
from typing import Dict, List, Set, Tuple, Optional
import json


class GraphAnalyzer:
    """知识图谱分析器 - 用于查询节点邻接关系"""
    
    def __init__(self, graphml_path: str):
        """初始化图谱分析器
        
        Args:
            graphml_path: GraphML文件路径
        """
        self.graphml_path = graphml_path
        self.tree = ET.parse(graphml_path)
        self.root = self.tree.getroot()
        
        # 解析命名空间
        self.ns = {'gml': 'http://graphml.graphdrawing.org/xmlns'}
        
        # 构建节点和边的索引
        self._build_indices()
    
    def _build_indices(self):
        """构建节点和边的快速查询索引"""
        # 节点索引 {node_id: node_info}
        self.nodes = {}
        for node in self.root.findall('.//gml:node', self.ns):
            node_id = node.get('id')
            node_info = self._parse_node_data(node)
            self.nodes[node_id] = node_info
        
        # 边索引
        self.edges = []
        self.outgoing_edges = {}  # {source_id: [edge_info, ...]}
        self.incoming_edges = {}  # {target_id: [edge_info, ...]}
        
        for edge in self.root.findall('.//gml:edge', self.ns):
            edge_info = self._parse_edge_data(edge)
            source = edge_info['source']
            target = edge_info['target']
            
            self.edges.append(edge_info)
            
            # 建立出边索引
            if source not in self.outgoing_edges:
                self.outgoing_edges[source] = []
            self.outgoing_edges[source].append(edge_info)
            
            # 建立入边索引
            if target not in self.incoming_edges:
                self.incoming_edges[target] = []
            self.incoming_edges[target].append(edge_info)
    
    def _parse_node_data(self, node_element) -> Dict:
        """解析节点数据"""
        node_id = node_element.get('id')
        data = {'id': node_id}
        
        for data_elem in node_element.findall('gml:data', self.ns):
            key = data_elem.get('key')
            value = data_elem.text or ''
            
            # 映射GraphML的key到有意义的名称
            if key == 'd0':
                data['title'] = value
            elif key == 'd1':
                data['entity_type'] = value
            elif key == 'd2':
                data['description'] = value
            elif key == 'd3':
                data['source_id'] = value
            elif key == 'd4':
                data['file_path'] = value
            elif key == 'd5':
                data['created_at'] = value
        
        return data
    
    def _parse_edge_data(self, edge_element) -> Dict:
        """解析边数据"""
        source = edge_element.get('source')
        target = edge_element.get('target')
        data = {'source': source, 'target': target}
        
        for data_elem in edge_element.findall('gml:data', self.ns):
            key = data_elem.get('key')
            value = data_elem.text or ''
            
            # 映射GraphML的key到有意义的名称
            if key == 'd6':
                data['weight'] = float(value) if value else 0.0
            elif key == 'd7':
                data['description'] = value
            elif key == 'd8':
                data['keywords'] = value
            elif key == 'd9':
                data['source_id'] = value
            elif key == 'd10':
                data['file_path'] = value
            elif key == 'd11':
                data['created_at'] = value
        
        return data
    
    def get_node_info(self, node_id: str) -> Optional[Dict]:
        """获取节点信息
        
        Args:
            node_id: 节点ID
            
        Returns:
            节点信息字典，包含title, description等
        """
        return self.nodes.get(node_id)
    
    def get_neighbors(self, node_id: str, direction: str = 'both') -> List[Dict]:
        """获取节点的邻接节点
        
        Args:
            node_id: 节点ID
            direction: 方向 ('in', 'out', 'both')
                - 'in': 只返回指向该节点的邻居（父节点）
                - 'out': 只返回该节点指向的邻居（子节点）
                - 'both': 返回所有邻居
        
        Returns:
            邻接节点列表，每个元素包含节点信息和边信息
        """
        neighbors = []
        
        if direction in ['out', 'both']:
            # 获取子节点（出边）
            for edge in self.outgoing_edges.get(node_id, []):
                target_id = edge['target']
                target_info = self.nodes.get(target_id, {})
                neighbors.append({
                    'node': target_info,
                    'edge': edge,
                    'relationship': 'child',
                    'direction': 'outgoing'
                })
        
        if direction in ['in', 'both']:
            # 获取父节点（入边）
            for edge in self.incoming_edges.get(node_id, []):
                source_id = edge['source']
                source_info = self.nodes.get(source_id, {})
                neighbors.append({
                    'node': source_info,
                    'edge': edge,
                    'relationship': 'parent',
                    'direction': 'incoming'
                })
        
        return neighbors
    
    def get_children(self, node_id: str) -> List[Dict]:
        """获取子节点"""
        return self.get_neighbors(node_id, direction='out')
    
    def get_parents(self, node_id: str) -> List[Dict]:
        """获取父节点"""
        return self.get_neighbors(node_id, direction='in')
    
    def get_siblings(self, node_id: str) -> List[Dict]:
        """获取兄弟节点（共享同一父节点的节点）"""
        siblings = []
        parents = self.get_parents(node_id)
        
        for parent_info in parents:
            parent_id = parent_info['node']['id']
            parent_children = self.get_children(parent_id)
            
            for child_info in parent_children:
                child_id = child_info['node']['id']
                if child_id != node_id:  # 排除自己
                    siblings.append(child_info)
        
        return siblings
    
    def get_path_to_root(self, node_id: str) -> List[Dict]:
        """获取从节点到根节点的路径"""
        path = []
        current_id = node_id
        visited = set()
        
        while current_id and current_id not in visited:
            visited.add(current_id)
            current_node = self.nodes.get(current_id)
            if current_node:
                path.append(current_node)
            
            # 找父节点
            parents = self.get_parents(current_id)
            if parents:
                current_id = parents[0]['node']['id']  # 取第一个父节点
            else:
                break
        
        return path
    
    def find_nodes_by_title(self, title_pattern: str, exact_match: bool = False) -> List[Dict]:
        """根据标题查找节点
        
        Args:
            title_pattern: 标题模式
            exact_match: 是否精确匹配
        
        Returns:
            匹配的节点列表
        """
        matches = []
        for node_id, node_info in self.nodes.items():
            node_title = node_info.get('title', '')
            
            if exact_match:
                if node_title == title_pattern:
                    matches.append(node_info)
            else:
                if title_pattern.lower() in node_title.lower():
                    matches.append(node_info)
        
        return matches
    
    def get_node_hierarchy_info(self, node_id: str) -> Dict:
        """获取节点的层级信息
        
        Returns:
            包含节点层级关系的完整信息
        """
        node_info = self.get_node_info(node_id)
        if not node_info:
            return {}
        
        return {
            'node': node_info,
            'parents': self.get_parents(node_id),
            'children': self.get_children(node_id),
            'siblings': self.get_siblings(node_id),
            'path_to_root': self.get_path_to_root(node_id),
            'depth': len(self.get_path_to_root(node_id)) - 1
        }
    
    def export_adjacency_list(self) -> Dict[str, List[str]]:
        """导出邻接表表示
        
        Returns:
            {node_id: [neighbor_id1, neighbor_id2, ...]}
        """
        adjacency_list = {}
        
        for node_id in self.nodes.keys():
            neighbors = self.get_neighbors(node_id, direction='both')
            adjacency_list[node_id] = [n['node']['id'] for n in neighbors]
        
        return adjacency_list
    
    def get_graph_statistics(self) -> Dict:
        """获取图谱统计信息"""
        # 统计不同类型的节点
        node_types = {}
        nodes_with_content = 0
        
        for node_info in self.nodes.values():
            entity_type = node_info.get('entity_type', 'unknown')
            node_types[entity_type] = node_types.get(entity_type, 0) + 1
            
            if node_info.get('description', '').strip():
                nodes_with_content += 1
        
        # 统计连接度
        in_degrees = {}
        out_degrees = {}
        
        for node_id in self.nodes.keys():
            in_degrees[node_id] = len(self.incoming_edges.get(node_id, []))
            out_degrees[node_id] = len(self.outgoing_edges.get(node_id, []))
        
        return {
            'total_nodes': len(self.nodes),
            'total_edges': len(self.edges),
            'node_types': node_types,
            'nodes_with_content': nodes_with_content,
            'content_ratio': nodes_with_content / len(self.nodes) if self.nodes else 0,
            'avg_in_degree': sum(in_degrees.values()) / len(in_degrees) if in_degrees else 0,
            'avg_out_degree': sum(out_degrees.values()) / len(out_degrees) if out_degrees else 0,
            'max_in_degree': max(in_degrees.values()) if in_degrees else 0,
            'max_out_degree': max(out_degrees.values()) if out_degrees else 0
        }


def analyze_node_adjacency(graphml_path: str, node_id: str) -> Dict:
    """分析特定节点的邻接关系
    
    Args:
        graphml_path: GraphML文件路径
        node_id: 要分析的节点ID
    
    Returns:
        节点邻接关系的详细信息
    """
    analyzer = GraphAnalyzer(graphml_path)
    return analyzer.get_node_hierarchy_info(node_id)


def find_empty_description_nodes(graphml_path: str) -> List[Dict]:
    """查找描述为空的节点及其邻接关系
    
    Args:
        graphml_path: GraphML文件路径
    
    Returns:
        描述为空的节点列表，包含邻接关系信息
    """
    analyzer = GraphAnalyzer(graphml_path)
    empty_nodes = []
    
    for node_id, node_info in analyzer.nodes.items():
        description = node_info.get('description', '').strip()
        if not description:
            hierarchy_info = analyzer.get_node_hierarchy_info(node_id)
            empty_nodes.append(hierarchy_info)
    
    return empty_nodes


if __name__ == "__main__":
    # 示例用法
    graphml_path = "backend/storage/20250813_172836_JGJT_152-2019/graph_chunk_entity_relation_副本.graphml"
    
    # 创建分析器
    analyzer = GraphAnalyzer(graphml_path)
    
    # 获取图谱统计信息
    stats = analyzer.get_graph_statistics()
    print("图谱统计信息:", json.dumps(stats, indent=2, ensure_ascii=False))
    
    # 分析特定节点
    target_node = "混凝土中钢筋检测技术标准-0"
    hierarchy_info = analyzer.get_node_hierarchy_info(target_node)
    print(f"\n节点 {target_node} 的层级信息:")
    print(json.dumps(hierarchy_info, indent=2, ensure_ascii=False))
