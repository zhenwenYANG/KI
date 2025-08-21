from typing import List, Dict, Any
import xml.etree.ElementTree as ET


def build_graphml(nodes: List[Dict[str, Any]], edges: List[Dict[str, Any]], out_path: str) -> None:
    ns = {
        "xmlns": "http://graphml.graphdrawing.org/xmlns",
        "xsi": "http://www.w3.org/2001/XMLSchema-instance",
        "schemaLocation": "http://graphml.graphdrawing.org/xmlns http://graphml.graphdrawing.org/xmlns/1.0/graphml.xsd",
    }

    root = ET.Element("graphml", attrib={
        "xmlns": ns["xmlns"],
        "xmlns:xsi": ns["xsi"],
        "xsi:schemaLocation": ns["schemaLocation"],
    })

    # Keys per provided spec
    # Edge keys
    ET.SubElement(root, "key", attrib={"id": "d11", "for": "edge", "attr.name": "created_at", "attr.type": "long"})
    ET.SubElement(root, "key", attrib={"id": "d10", "for": "edge", "attr.name": "file_path", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d9", "for": "edge", "attr.name": "source_id", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d8", "for": "edge", "attr.name": "keywords", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d7", "for": "edge", "attr.name": "description", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d6", "for": "edge", "attr.name": "weight", "attr.type": "double"})

    # Node keys
    ET.SubElement(root, "key", attrib={"id": "d5", "for": "node", "attr.name": "created_at", "attr.type": "long"})
    ET.SubElement(root, "key", attrib={"id": "d4", "for": "node", "attr.name": "file_path", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d3", "for": "node", "attr.name": "source_id", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d2", "for": "node", "attr.name": "description", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d1", "for": "node", "attr.name": "entity_type", "attr.type": "string"})
    ET.SubElement(root, "key", attrib={"id": "d0", "for": "node", "attr.name": "entity_id", "attr.type": "string"})

    graph = ET.SubElement(root, "graph", attrib={"edgedefault": "undirected"})

    for n in nodes:
        node_el = ET.SubElement(graph, "node", attrib={"id": n["id"]})
        ndata = n["d"]
        for key in ["d0", "d1", "d2", "d3", "d4", "d5"]:
            data_el = ET.SubElement(node_el, "data", attrib={"key": key})
            value = ndata.get(key, "")
            data_el.text = str(value)

    for e in edges:
        edge_el = ET.SubElement(graph, "edge", attrib={"source": e["source"], "target": e["target"]})
        edata = e["d"]
        for key in ["d6", "d7", "d8", "d9", "d10", "d11"]:
            data_el = ET.SubElement(edge_el, "data", attrib={"key": key})
            value = edata.get(key, "")
            data_el.text = str(value)

    tree = ET.ElementTree(root)
    # Ensure pretty print (minimal): write unicode
    ET.indent(tree, space="  ", level=0)  # type: ignore[attr-defined]
    tree.write(out_path, encoding="utf-8", xml_declaration=True)


