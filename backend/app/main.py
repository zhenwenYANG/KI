from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import Dict, Any, List
import os
import io
import time
import uuid
import json

from .config import settings
from .utils.anchors import slugify_title, generate_chunk_id
from .graph.graphml_builder import build_graphml
from .parsers.markdown_parser import parse_markdown_document, ParsedSection
from .parsers.docx_parser import parse_docx_document
from .parsers.json_parser import parse_content_list_json
from .llm.titler import infer_structure_with_llm_if_needed, document_has_headings, build_paragraph_chain_with_llm
from .utils.hierarchy import normalize_hierarchy
from .llm.json_structurer import infer_sections_from_json_path
from .utils.toc import collapse_toc_sections
from .llm.validator import validate_and_fix_sections, refine_nodes_with_llm
from .llm.combined_structurer import infer_sections_from_md_and_json
from .llm.content_merger import merge_enumerated_items_with_llm, enhance_nodes_with_neighbor_info
from .llm.enhanced_validator import enhance_nodes_with_llm_context
from .utils.refine import align_with_markdown, should_align_with_markdown, enforce_numeric_chapter_boundaries


class UploadResponse(BaseModel):
    job_id: str
    graphml_path: str
    nodes: List[Dict[str, Any]]
    edges: List[Dict[str, Any]]
    html_preview_path: str


app = FastAPI(title="Doc-KG Builder")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"]
    ,
    allow_headers=["*"]
)


def ensure_dir(path: str) -> None:
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def sections_to_nodes_edges(sections: List[ParsedSection], file_name: str, content_list: List[Dict[str, Any]] = None) -> Dict[str, Any]:
    now = int(time.time())
    nodes: List[Dict[str, Any]] = []
    edges: List[Dict[str, Any]] = []

    id_to_anchor: Dict[str, str] = {}
    anchor_to_section: Dict[str, ParsedSection] = {s.anchor: s for s in sections}
    children: Dict[str, List[ParsedSection]] = {}
    for s in sections:
        if s.parent_anchor:
            children.setdefault(s.parent_anchor, []).append(s)

    # Utilities to extract page_idx/page_refs from section content text
    import re
    _page_idx_re = re.compile(r"\[page_idx=([^\]]+)\]")
    _page_refs_re = re.compile(r"\[page_refs=([^\]]+)\]")

    def _parse_meta_from_text(text: str) -> (List[str], List[str]):
        if not text:
            return [], []
        idxs: List[str] = []
        refs: List[str] = []
        for m in _page_idx_re.finditer(text):
            for token in m.group(1).split(','):
                token = token.strip()
                if token and token not in idxs:
                    idxs.append(token)
        for m in _page_refs_re.finditer(text):
            for token in m.group(1).split(','):
                token = token.strip()
                if token and token not in refs:
                    refs.append(token)
        return idxs, refs

    # Aggregate page metadata up the tree for headings without own content
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def _aggregate_meta(anchor: str) -> (List[str], List[str]):
        sec = anchor_to_section.get(anchor)
        if not sec:
            return [], []
        idxs: List[str] = []
        refs: List[str] = []
        # Prefer explicit attributes if present
        if getattr(sec, "page_idx", None) is not None:
            val = str(sec.page_idx)
            if val and val not in idxs:
                idxs.append(val)
        if getattr(sec, "page_refs", None):
            for r in (sec.page_refs or []):
                r = str(r)
                if r and r not in refs:
                    refs.append(r)
        # Also parse from own content
        pidx, prefs = _parse_meta_from_text(getattr(sec, "content", ""))
        for v in pidx:
            if v not in idxs:
                idxs.append(v)
        for v in prefs:
            if v not in refs:
                refs.append(v)
        # Accumulate from children
        for ch in children.get(anchor, []):
            cidx, crefs = _aggregate_meta(ch.anchor)
            for v in cidx:
                if v not in idxs:
                    idxs.append(v)
            for v in crefs:
                if v not in refs:
                    refs.append(v)
        # Keep small to avoid oversized descriptions
        if len(idxs) > 5:
            idxs = idxs[:5]
        if len(refs) > 12:
            refs = refs[:12]
        return idxs, refs

    # Helper: derive edge description from child's content/title when explicit description is absent
    def _derive_edge_description(child: ParsedSection) -> str:
        text = (child.content or "").strip()
        if text:
            # remove metadata lines like [page_idx=..] / [page_refs=..]
            lines = [ln for ln in text.split("\n") if not ln.startswith("[page_")]
            # use first non-empty paragraph (split by blank line)
            para = []
            for ln in lines:
                if ln.strip():
                    para.append(ln.strip())
                else:
                    if para:
                        break
            candidate = " ".join(para).strip()
            if candidate:
                return candidate[:240]
        # fallback to child's title
        return (child.title or "").strip()[:240]

    # Build nodes
    for sec in sections:
        # 若明确标记为非节点（如列表项/步骤），将其文本合并到父节点并跳过节点创建
        if getattr(sec, "is_node", None) is False:
            parent_anchor = getattr(sec, "parent_anchor", None)
            if parent_anchor and parent_anchor in anchor_to_section:
                parent = anchor_to_section[parent_anchor]
                # 生成元信息前缀
                prefixes: List[str] = []
                direct_idx = [str(sec.page_idx)] if getattr(sec, "page_idx", None) is not None else []
                direct_refs = []
                try:
                    if getattr(sec, "page_refs", None):
                        direct_refs = list(map(str, sec.page_refs))  # type: ignore[arg-type]
                except Exception:
                    direct_refs = []
                if direct_idx:
                    prefixes.append(f"[page_idx={','.join(direct_idx)}]")
                if direct_refs:
                    prefixes.append(f"[page_refs={','.join(direct_refs)}]")
                page_prefix = ("\n".join(prefixes) + ("\n" if prefixes else ""))
                merged_text = (sec.title or "").strip()
                if (sec.content or "").strip():
                    merged_text += "\n" + sec.content.strip()
                if parent.content:
                    parent.content += "\n\n" + page_prefix + merged_text
                else:
                    parent.content = page_prefix + merged_text
            # 跳过节点输出
            continue
        node_id = sec.anchor
        id_to_anchor[node_id] = sec.anchor
        # Prepend page index and page_refs prefixes; if missing, aggregate from descendants
        prefixes: List[str] = []
        # direct attributes
        direct_idx = [str(sec.page_idx)] if getattr(sec, "page_idx", None) is not None else []
        direct_refs = []
        try:
            if getattr(sec, "page_refs", None):
                direct_refs = list(map(str, sec.page_refs))  # type: ignore[arg-type]
        except Exception:
            direct_refs = []
        agg_idx, agg_refs = _aggregate_meta(sec.anchor)
        idx_list = direct_idx or agg_idx
        refs_list = direct_refs or agg_refs
        if idx_list:
            prefixes.append(f"[page_idx={','.join(idx_list)}]")
        if refs_list:
            prefixes.append(f"[page_refs={','.join(refs_list)}]")
        page_prefix = ("\n".join(prefixes) + ("\n" if prefixes else ""))
        # Enhanced page_refs handling - prefer from section attributes
        enhanced_page_refs = ""
        if hasattr(sec, 'page_refs') and getattr(sec, 'page_refs'):
            enhanced_page_refs = str(getattr(sec, 'page_refs'))
        elif refs_list:
            enhanced_page_refs = ",".join(refs_list)

        # Get neighbor information for keywords field
        neighbors_info = ""
        if hasattr(sec, 'neighbors') and getattr(sec, 'neighbors'):
            neighbors_info = str(getattr(sec, 'neighbors'))

        nodes.append({
            "id": node_id,
            "title": sec.title,
            "level": sec.level,
            "anchor": sec.anchor,
            "description": f"{page_prefix}{sec.content or ''}",
            "page_refs": enhanced_page_refs,
            "keywords": neighbors_info,  # Store neighbor info in keywords field
            "d": {
                "d0": sec.title,
                "d1": "document" if sec.level == 0 else "section",
                "d2": f"{page_prefix}{sec.content or ''}",
                "d3": generate_chunk_id(f"{file_name}:{sec.title}"),
                "d4": file_name,
                "d5": now,
            }
        })

    # Build edges (parent-child)
    for sec in sections:
        if getattr(sec, "is_node", None) is False:
            continue
        if sec.parent_anchor is None:
            continue
        parent = sec.parent_anchor
        description = sec.edge_description or _derive_edge_description(sec)
        weight = max(0.0, min(10.0, len(description) / 200.0))
        edges.append({
            "source": parent,
            "target": sec.anchor,
            "description": description,
            "d": {
                "d6": float(weight),
                "d7": description,
                "d8": "",
                "d9": generate_chunk_id(f"{file_name}:{parent}->{sec.title}"),
                "d10": file_name,
                "d11": now,
            }
        })

    # Ensure connectivity: every non-root section must have one incoming edge
    root_ids = [s.anchor for s in sections if s.level == 0]
    root_id = root_ids[0] if root_ids else None
    if root_id is not None:
        children_with_edge = {e["target"] for e in edges}
        for s in sections:
            if getattr(s, "is_node", None) is False:
                continue
            if s.anchor == root_id:
                continue
            if s.anchor not in children_with_edge:
                description = s.edge_description or _derive_edge_description(s)
                weight = max(0.0, min(10.0, len(description) / 200.0))
                edges.append({
                    "source": s.parent_anchor or root_id,
                    "target": s.anchor,
                    "description": description,
                    "d": {
                        "d6": float(weight),
                        "d7": description,
                        "d8": "",
                        "d9": generate_chunk_id(f"{file_name}:{s.parent_anchor or root_id}->{s.title}"),
                        "d10": file_name,
                        "d11": now,
                    }
                })

    return {"nodes": nodes, "edges": edges}


def build_graph_from_local(md_path: str, json_path: str, out_path: str) -> Dict[str, Any]:
    """Build GraphML by reading local markdown_path.md (wrapped JSON) and content_list_path.json.

    - Root node title uses the markdown file's filename field
    - Headings are connected by parent->child edges according to levels
    - Node descriptions include the section正文，并带有 [page_idx=..] 和 [page_refs=..] 元信息
    """
    # Read markdown: support either JSON wrapper {content, filename} or plain markdown text
    with open(md_path, "r", encoding="utf-8") as f:
        md_wrapper_text = f.read()
    try:
        md_wrapper = None
        try:
            md_wrapper = json.loads(md_wrapper_text)
        except Exception:
            # fallback: try to locate a JSON object within the text
            start = md_wrapper_text.find("{")
            end = md_wrapper_text.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidate = md_wrapper_text[start:end+1]
                try:
                    md_wrapper = json.loads(candidate)
                except Exception:
                    md_wrapper = None
        if isinstance(md_wrapper, dict):
            md_text = str(md_wrapper.get("content", ""))
            md_file_name = str(md_wrapper.get("filename", os.path.basename(md_path) or "markdown.md"))
        else:
            # treat as plain markdown
            md_text = md_wrapper_text
            md_file_name = os.path.basename(md_path) or "markdown.md"
    except Exception:
        # final fallback: treat as plain markdown
        md_text = md_wrapper_text
        md_file_name = os.path.basename(md_path) or "markdown.md"

    # Read JSON chunks
    with open(json_path, "r", encoding="utf-8") as f:
        json_text = f.read()

    # Parse content_list_data for enhanced processing
    try:
        content_list_data = json.loads(json_text)
        if not isinstance(content_list_data, list):
            content_list_data = []
    except Exception:
        content_list_data = []

    print("🚀 开始DeepSeek增强的多阶段处理...")
    
    # Phase 1: 基础解析
    print("📖 Phase 1: 基础文档解析...")
    sections = infer_sections_from_md_and_json(md_text, json_text, md_file_name)
    md_titles = {s.title for s in parse_markdown_document(md_text, "markdown") if s.level >= 1}
    if not sections:
        sections = infer_sections_from_json_path(json_text, md_file_name)
    if not sections:
        sections = parse_content_list_json(json_text, md_file_name)
    # New: If no headings at all, build paragraph chain with LLM titling
    if sections and not document_has_headings(sections):
        paragraph_sections = build_paragraph_chain_with_llm(md_text, md_file_name)
        if paragraph_sections:
            sections = paragraph_sections

    # Phase 2: 基础结构规范化
    print("🔧 Phase 2: 结构规范化...")
    sections = normalize_hierarchy(sections)
    sections = collapse_toc_sections(sections)
    if md_titles and should_align_with_markdown(sections, md_titles):
        sections = align_with_markdown(sections, md_titles)
    sections = enforce_numeric_chapter_boundaries(sections)
    
    # Phase 3: LLM节点精炼
    print("🧠 Phase 3: LLM节点精炼...")
    try:
        sections = refine_nodes_with_llm(sections, md_text)
        sections = normalize_hierarchy(sections)
    except Exception as e:
        print(f"LLM节点精炼失败: {e}")

    # Phase 4: 智能层级修正
    print("🎯 Phase 4: 智能层级修正...")
    try:
        from .utils.hierarchy_fix import fix_document_hierarchy
        sections = fix_document_hierarchy(sections)
    except Exception as e:
        print(f"层级修正失败: {e}")
    
    # Phase 5: 智能内容合并（编号列表项合并到父节点）
    print("🔄 Phase 5: 智能内容合并（关键阶段）...")
    try:
        sections = merge_enumerated_items_with_llm(sections, content_list_data)
    except Exception as e:
        print(f"内容合并失败: {e}")

    # Phase 5.5: LLM上下文判定（节点/列表项）与内容增强（可选）
    try:
        sections = enhance_nodes_with_llm_context(sections, content_list_data, md_text)
    except Exception as e:
        print(f"LLM上下文增强失败: {e}")

    # Phase 5.6: 规则兜底 - 将枚举/说明类父节点下的编号项强制标记为非节点
    import re as _re
    def _is_enumerative_parent_title(title: str) -> bool:
        t = (title or '').strip()
        t_norm = ''.join(t.split())
        cues = ['如下', '下列', '步骤', '准备工作', '要求', '应', '方法', '注意事项', '说明', '用词说明', '用词', '释义']
        return t.endswith('：') or any(c in t_norm for c in cues)
    _list_item_pat = _re.compile(r"^\s*(?:\(?\d+\)?[、\.．\)：:]\s+|\d+\s+|[一二三四五六七八九十]+[、\.．]\s+)\S+")
    _compact_item_pat = _re.compile(r"^[1-9][^\d\s]{0,2}(采用|应|宜|不应|必须|可以|需|需要|根据|将|测量|记录|标记|固定)")
    # Build parent map
    anchor_to_sec = {s.anchor: s for s in sections}
    for s in sections:
        if s.parent_anchor and s.parent_anchor in anchor_to_sec:
            parent = anchor_to_sec[s.parent_anchor]
            if _is_enumerative_parent_title(parent.title):
                title = (s.title or '').strip()
                if _list_item_pat.match(title) or _compact_item_pat.match(title):
                    s.is_node = False
    
    # Phase 6: 添加邻节点信息
    print("🔗 Phase 6: 添加邻节点信息...")
    try:
        sections = enhance_nodes_with_neighbor_info(sections)
    except Exception as e:
        print(f"邻节点信息添加失败: {e}")

    print("🎉 DeepSeek增强处理完成!")

    # Build nodes/edges and write GraphML with enhanced content_list support  
    graph_data = sections_to_nodes_edges(sections, md_file_name, content_list_data)
    nodes = graph_data["nodes"]
    edges = graph_data["edges"]

    # Ensure task-scoped output under storage root when writing to storage root directly
    storage_root = settings.STORAGE_DIR
    try:
        out_dir = os.path.dirname(out_path)
        if os.path.normpath(out_dir) == os.path.normpath(storage_root):
            job_id = time.strftime("%Y%m%d_%H%M%S") + "_" + str(uuid.uuid4())[:8]
            job_dir = os.path.join(storage_root, job_id)
            ensure_dir(job_dir)
            out_path = os.path.join(job_dir, os.path.basename(out_path) or "graph_chunk_entity_relation_副本.graphml")
    except Exception:
        pass

    build_graphml(nodes, edges, out_path)

    return {"nodes": nodes, "edges": edges, "out_path": out_path}


@app.post("/upload", response_model=UploadResponse)
async def upload(file: UploadFile = File(...), md_file: UploadFile = File(None)):
    file_bytes = await file.read()
    file_name = file.filename or "uploaded"
    ext = os.path.splitext(file_name)[1].lower()

    if ext not in [".md", ".markdown", ".docx", ".json"]:
        raise HTTPException(status_code=400, detail="Only .md/.markdown/.docx/.json are supported")

    job_id = str(uuid.uuid4())
    job_dir = os.path.join(settings.STORAGE_DIR, job_id)
    ensure_dir(job_dir)

    # 保存上传文件到 uploads/{job_id}
    try:
        up_dir = os.path.join(settings.UPLOADS_DIR, job_id)
        ensure_dir(up_dir)
        # 保存主文件
        try:
            await file.seek(0)
            raw = await file.read()
            with open(os.path.join(up_dir, file.filename or "uploaded"), "wb") as wf:
                wf.write(raw)
        except Exception:
            pass
        # 保存 md 文件（如果提供）
        if md_file is not None:
            try:
                await md_file.seek(0)
                raw_md = await md_file.read()
                with open(os.path.join(up_dir, md_file.filename or "uploaded.md"), "wb") as wm:
                    wm.write(raw_md)
            except Exception:
                pass
    except Exception:
        pass

    # Parse sections
    if ext in [".md", ".markdown"]:
        text = file_bytes.decode("utf-8", errors="ignore")
        sections = parse_markdown_document(text, file_name)
        md_titles = {s.title for s in sections if s.level >= 1}
    elif ext == ".docx":
        stream = io.BytesIO(file_bytes)
        sections = parse_docx_document(stream, file_name)
        md_titles = set()
    else:
        # .json: prefer combined LLM structurer when markdown provided
        text = file_bytes.decode("utf-8", errors="ignore")
        if md_file is not None:
            md_bytes = await md_file.read()
            md_text = md_bytes.decode("utf-8", errors="ignore")
            md_titles = {s.title for s in parse_markdown_document(md_text, "markdown") if s.level >= 1}
            sections = infer_sections_from_md_and_json(md_text, text, file_name)
            if not sections:
                sections = infer_sections_from_json_path(text, file_name)
        else:
            sections = infer_sections_from_json_path(text, file_name)
            md_titles = set()
        if not sections:
            sections = parse_content_list_json(text, file_name)
        sections = normalize_hierarchy(sections)
        # Globally fold any TOC-like headings/blocks into a single TOC node description
        sections = collapse_toc_sections(sections)
        # Demote anything not appearing in markdown headings (if provided) with overlap guard
        if md_titles and should_align_with_markdown(sections, md_titles):
            sections = align_with_markdown(sections, md_titles)
        # Ensure chapter boundaries are respected even after alignment
        sections = enforce_numeric_chapter_boundaries(sections)

    # If no headings and LLM enabled, infer structure
    if ext != ".json":
        # If there are no headings, prefer paragraph chain mode; else run original enhancement
        if not document_has_headings(sections):
            sections = build_paragraph_chain_with_llm(text, file_name)
        else:
            sections = await infer_structure_with_llm_if_needed(sections, file_bytes, ext, file_name)
        sections = normalize_hierarchy(sections)
        sections = collapse_toc_sections(sections)
        sections = validate_and_fix_sections(sections)
        sections = normalize_hierarchy(sections)

    # Build nodes/edges
    graph_data = sections_to_nodes_edges(sections, file_name)
    nodes = graph_data["nodes"]
    edges = graph_data["edges"]

    # Build HTML preview with anchors
    html_lines: List[str] = ["<div class=\"doc-preview\">"]
    for sec in sections:
        if sec.level == 0:
            # Root doc title as h1
            html_lines.append(f"<h1 id=\"{sec.anchor}\" data-node-id=\"{sec.anchor}\">{sec.title}</h1>")
        else:
            h = max(1, min(6, sec.level))
            # Render edge lead-in paragraph (parent -> this) if available, so clicking可以映射到边
            if sec.edge_description:
                parent_anchor_attr = sec.parent_anchor or ""
                html_lines.append(
                    f"<p data-edge-source=\"{parent_anchor_attr}\" data-edge-target=\"{sec.anchor}\">{sec.edge_description}</p>"
                )
            html_lines.append(f"<h{h} id=\"{sec.anchor}\" data-node-id=\"{sec.anchor}\">{sec.title}</h{h}>")
        if sec.content:
            # simple paragraph rendering; content is plain text
            for para in sec.content.split("\n\n"):
                if para.strip():
                    html_lines.append(f"<p data-node-id=\"{sec.anchor}\">{para}</p>")
    html_lines.append("</div>")
    html_lines.append("<script>\n"
                    "document.addEventListener('click',function(e){\n"
                    "  var t=e.target;\n"
                    "  // edge click: paragraph with data-edge-source/target\n"
                    "  if(t && t.dataset && t.dataset.edgeSource && t.dataset.edgeTarget && window.parent){\n"
                    "    try{window.parent.postMessage({type:'edgeClick',source:t.dataset.edgeSource,target:t.dataset.edgeTarget},'*');}catch(err){}\n"
                    "    return;\n"
                    "  }\n"
                    "  // node click: bubble up to element with data-node-id\n"
                    "  while(t && !(t.dataset && t.dataset.nodeId)){t=t.parentElement;}\n"
                    "  if(t && t.dataset && t.dataset.nodeId && window.parent){\n"
                    "    try{window.parent.postMessage({type:'headingClick',nodeId:t.dataset.nodeId},'*');}catch(err){}\n"
                    "  }\n"
                    "});\n"
                    "window.addEventListener('message',function(e){try{if(e&&e.data&&e.data.type==='focusAnchor'&&e.data.anchor){var el=document.getElementById(e.data.anchor); if(el){el.scrollIntoView({behavior:'smooth',block:'start'});}}}catch(err){}});\n"
                    "</script>")
    html_preview = "\n".join(html_lines)

    html_path = os.path.join(job_dir, "preview.html")
    with open(html_path, "w", encoding="utf-8") as f:
        f.write(html_preview)

    # Build GraphML
    graphml_path = os.path.join(job_dir, "graph_chunk_entity_relation_副本.graphml")
    build_graphml(nodes, edges, graphml_path)

    return UploadResponse(
        job_id=job_id,
        graphml_path=graphml_path,
        nodes=[{"id": n["id"], "title": n["title"], "level": n["level"], "anchor": n["anchor"], "description": n.get("description", "")} for n in nodes],
        edges=[{"sourceId": e["source"], "targetId": e["target"], "description": e["description"]} for e in edges],
        html_preview_path=html_path,
    )


@app.post("/build-graph")
async def build_graph_api(json_file: UploadFile = File(...), md_file: UploadFile = File(...)):
    """显式接口：同时上传 JSON 与 MD 生成图谱，并保存上传文件到 uploads/{job_id}/。"""
    resp = await upload(file=json_file, md_file=md_file)
    # 将上传文件复制到 uploads/{job_id}
    try:
        upload_dir = os.path.join(settings.UPLOADS_DIR, resp.job_id)
        ensure_dir(upload_dir)
        for f, name in ((json_file, json_file.filename or "content.json"), (md_file, md_file.filename or "markdown.md")):
            try:
                await f.seek(0)
                data = await f.read()
                with open(os.path.join(upload_dir, name), "wb") as out_f:
                    out_f.write(data)
            except Exception:
                continue
    except Exception:
        pass
    return resp


@app.get("/graphml/{job_id}")
async def download_graphml(job_id: str):
    graphml_path = os.path.join(settings.STORAGE_DIR, job_id, "graph_chunk_entity_relation_副本.graphml")
    if not os.path.exists(graphml_path):
        raise HTTPException(status_code=404, detail="GraphML not found")
    return FileResponse(graphml_path, media_type="application/graphml+xml", filename="graph_chunk_entity_relation_副本.graphml")


@app.get("/preview/{job_id}", response_class=HTMLResponse)
async def preview(job_id: str):
    html_path = os.path.join(settings.STORAGE_DIR, job_id, "preview.html")
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="Preview not found")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


# Static hosting for a minimal front page
static_dir = os.path.join(os.path.dirname(__file__), "static")
if os.path.isdir(static_dir):
    app.mount("/static", StaticFiles(directory=static_dir), name="static")


@app.get("/")
async def root():
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        with open(index_path, "r", encoding="utf-8") as f:
            return HTMLResponse(content=f.read())
    return HTMLResponse("<html><body><h1>Doc-KG Builder</h1><p>Upload at /static/index.html</p></body></html>")


@app.get("/graphs")
def list_graphs():
    """列出 storage 下所有任务的图谱文件信息。"""
    items: List[Dict[str, Any]] = []
    try:
        for name in os.listdir(settings.STORAGE_DIR):
            job_dir = os.path.join(settings.STORAGE_DIR, name)
            if not os.path.isdir(job_dir):
                continue
            graph_path = os.path.join(job_dir, "graph_chunk_entity_relation_副本.graphml")
            preview_path = os.path.join(job_dir, "preview.html")
            if os.path.exists(graph_path):
                try:
                    mtime = os.path.getmtime(graph_path)
                except Exception:
                    mtime = 0.0
                items.append({
                    "job_id": name,
                    "graphml_path": graph_path,
                    "preview_path": preview_path if os.path.exists(preview_path) else "",
                    "download_url": f"/graphml/{name}",
                    "preview_url": f"/preview/{name}",
                    "modified_at": mtime,
                })
        # 按时间倒序
        items.sort(key=lambda x: x.get("modified_at", 0), reverse=True)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"List graphs failed: {e}")
    return {"items": items}




# Allow direct script execution with fixed port 1010
if __name__ == "__main__":
    try:
        import uvicorn  # type: ignore
    except Exception:
        raise RuntimeError("uvicorn is required to run the server. Install with: pip install uvicorn")
    uvicorn.run(app, host="0.0.0.0", port=1010)