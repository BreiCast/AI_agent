"""
Confluence → RAG Agent
======================
A single-file Python script that:
1) Ingests a Confluence XML space export (.zip),
2) Parses and cleans page content,
3) Chunks text and builds a FAISS vector index using OpenAI embeddings,
4) Answers questions via Retrieval-Augmented Generation (RAG) with citations.

Usage
-----
# 1) Install deps (Python 3.10+ recommended)
python -m venv .venv && source .venv/bin/activate
pip install --upgrade pip
pip install beautifulsoup4 lxml numpy faiss-cpu openai tiktoken

# 2) Set your API key
export OPENAI_API_KEY=sk-...

# 3) Build the index from your Confluence export .zip
python confluence_rag.py build --zip /path/to/space-export.zip --out ./index

# 4) Ask questions
python confluence_rag.py ask   --index ./index --q "How do we deploy the app?"

# 5) (Optional) Rebuild incrementally by pointing to a new .zip; it will reuse the same index dir.

Notes
-----
• Works offline after index is built (API calls only for embeddings or chat responses).
• Keeps page-level citations (title + logical URL when available) in answers.
• Uses cosine similarity + MMR re-ranking to reduce redundancy.
• Designed to be simple: no external services beyond OpenAI; vector store is local FAISS.

Security
--------
• All parsed content and the FAISS index stay on disk in the folder you specify.
• You control what leaves your environment (embeddings + questions go to OpenAI by default).
  If you need 100% local, swap out the embedding and generation calls with a local model.
"""

from __future__ import annotations
import argparse
import os
import re
import json
import math
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
from bs4 import BeautifulSoup
from lxml import etree
import faiss  # type: ignore

# OpenAI API (>=1.0)
try:
    from openai import OpenAI
except Exception as e:  # pragma: no cover
    OpenAI = None  # type: ignore

# Load .env file if it exists
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    for line in _env_path.read_text().splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ[key.strip()] = value.strip()

# ---------------
# Config Defaults
# ---------------
EMBED_MODEL = os.environ.get("EMBED_MODEL", "text-embedding-3-large")
CHAT_MODEL = os.environ.get("CHAT_MODEL", "gpt-5-mini")
CHUNK_SIZE = int(os.environ.get("CHUNK_SIZE", 900))          # ~900 tokens/words heuristic
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", 200))    # overlap for context continuity
TOP_K = int(os.environ.get("TOP_K", 6))
MMR_LAMBDA = float(os.environ.get("MMR_LAMBDA", 0.5))        # 0 = more diversity, 1 = more similarity

# ---------------
# Data Classes
# ---------------
@dataclass
class DocChunk:
    page_id: str
    page_title: str
    page_url: str | None
    text: str

# ---------------
# Utility
# ---------------

def normalize_ws(text: str) -> str:
    text = re.sub(r"\u00A0", " ", text)   # non-breaking space
    text = re.sub(r"\s+", " ", text).strip()
    return text


def html_to_text(html: str) -> str:
    # Remove scripts/styles, then extract visible text
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style"]):
        tag.extract()
    # Keep headings and list markers roughly intact
    for br in soup.find_all(["br", "p", "li", "h1", "h2", "h3", "h4", "h5", "h6"]):
        br.insert_after("\n")
    text = soup.get_text(" ")
    return normalize_ws(text)


def token_chunks(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    # Simple whitespace chunking (tokenizer-free). Replace with tiktoken if you need token-precise sizes.
    words = text.split()
    if not words:
        return []
    chunks = []
    i = 0
    while i < len(words):
        chunk = words[i:i+size]
        chunks.append(" ".join(chunk))
        if i + size >= len(words):
            break
        i += max(1, size - overlap)
    return chunks


# ---------------
# Confluence XML Parsing
# ---------------

def parse_confluence_zip(zip_path: Path) -> List[Dict[str, Any]]:
    """Return a list of page dicts with keys: id, title, url (maybe), html.
    Handles common Space XML format where entities.xml contains content bodies in storage format.
    """
    pages: List[Dict[str, Any]] = []
    with zipfile.ZipFile(zip_path, 'r') as zf:
        # Find the main entities file - try multiple possible names
        xml_name = None
        possible_names = ["entities.xml", "entities", "export.xml", "space.xml"]
        
        for name in zf.namelist():
            if any(name.endswith(pn) or pn in name for pn in possible_names):
                if name.endswith('.xml'):
                    xml_name = name
                    break
        
        # If still not found, get the first XML file
        if not xml_name:
            xml_files = [n for n in zf.namelist() if n.endswith('.xml')]
            if xml_files:
                xml_name = xml_files[0]
                print(f"Using XML file: {xml_name}")
        
        if not xml_name:
            raise FileNotFoundError(f"No XML file found in the export .zip. Files: {zf.namelist()[:10]}")

        with zf.open(xml_name) as f:
            tree = etree.parse(f)

        # Confluence export varies slightly by version; we aim for robust extraction.
        # Many exports structure content under <object class="Page"> or <object class="ContentEntityObject"> etc.
        # We collect any node that seems to be a wiki page and has a storage body.
        objects = tree.findall(".//object")
        print(f"Found {len(objects)} <object> elements in XML")
        
        # Also try finding pages/content in other formats
        all_elements = tree.findall(".//*")
        print(f"Total elements in XML: {len(all_elements)}")
        
        # Check for different object class patterns
        classes_found = set()
        for obj in objects[:50]:
            cls = obj.get("class", "")
            if cls:
                classes_found.add(cls)
        print(f"Sample object classes found: {list(classes_found)[:10]}")
        
        for obj in objects:
            cls = obj.get("class", "")
            # Try more flexible matching
            if "Page" not in cls and "Content" not in cls and "Blog" not in cls and "Space" not in cls.lower():
                # Also check if it has body content
                has_body = obj.find(".//property[@name='body']") is not None
                if not has_body:
                    continue

            # id
            page_id = None
            id_el = obj.find("./id")
            if id_el is not None and id_el.text:
                page_id = id_el.text.strip()
            if not page_id:
                # fallback to entity-id style
                page_id = obj.get("id") or f"unknown-{len(pages)}"

            # title
            title = None
            for p in obj.findall("./property"):
                if p.get("name") in {"title", "name"} and p.text:
                    title = p.text
            if not title:
                # some exports nest under <property name="title"><string>...</string></property>
                for p in obj.findall("./property[@name='title']/*"):
                    if p.text:
                        title = p.text
                        break
            title = normalize_ws(title or f"Untitled {page_id}")

            # body.storage.value variant - try multiple approaches
            body_html = None
            body_prop = obj.find(".//property[@name='body']")
            if body_prop is not None:
                # Try storage property
                storage = body_prop.find(".//property[@name='storage']")
                if storage is None:
                    # Try BodyContent object
                    storage = body_prop.find(".//object[@class='BodyContent']")
                if storage is None:
                    # Try direct value in body
                    storage = body_prop
                
                if storage is not None:
                    # try <property name="value"><![CDATA[...]]></property>
                    val = storage.find(".//property[@name='value']")
                    if val is not None:
                        if val.text:
                            body_html = val.text
                        else:
                            # Check CDATA
                            body_html = val.text if val.text else None
                    else:
                        # sometimes value is a <string>
                        st = storage.find(".//string")
                        if st is not None and st.text:
                            body_html = st.text
                        else:
                            # Try direct text content
                            if storage.text:
                                body_html = storage.text
                            # Try getting all text from storage
                            elif len(storage) == 0 and storage.text is None:
                                # Last resort: get all text descendants
                                all_text = "".join(storage.itertext())
                                if all_text.strip():
                                    body_html = all_text
            
            # Also try alternative body locations
            if not body_html:
                # Try body.content property
                body_content = obj.find(".//property[@name='content']")
                if body_content is not None and body_content.text:
                    body_html = body_content.text
            
            # URL (may not be present). Often under property name="url" or derived from title.
            page_url = None
            url_prop = obj.find(".//property[@name='url']")
            if url_prop is not None and url_prop.text:
                page_url = url_prop.text.strip()

            if not body_html:
                continue  # skip empty pages

            pages.append({
                "id": page_id,
                "title": title,
                "url": page_url,
                "html": body_html,
            })

    return pages


# ---------------
# Embeddings + FAISS Index
# ---------------

def get_openai_client():
    if OpenAI is None:
        raise RuntimeError("openai package not available. Run: pip install openai")
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("Set OPENAI_API_KEY env var.")
    return OpenAI(api_key=api_key)


def embed_texts(texts: List[str], batch: int = 50) -> np.ndarray:
    client = get_openai_client()
    vectors: List[List[float]] = []
    total_batches = (len(texts) + batch - 1) // batch
    for i in range(0, len(texts), batch):
        batch_num = i // batch + 1
        if total_batches > 1:
            print(f"  Embedding batch {batch_num}/{total_batches}...", end="\r", flush=True)
        batch_texts = texts[i:i+batch]
        resp = client.embeddings.create(model=EMBED_MODEL, input=batch_texts)
        vectors.extend([d.embedding for d in resp.data])
    if total_batches > 1:
        print()  # New line after progress
    return np.array(vectors, dtype=np.float32)


def build_faiss(index_dir: Path, chunks: List[DocChunk]) -> None:
    index_dir.mkdir(parents=True, exist_ok=True)

    # Persist metadata
    print("Saving metadata...")
    meta = [{
        "page_id": c.page_id,
        "page_title": c.page_title,
        "page_url": c.page_url,
        "text": c.text,
    } for c in chunks]
    (index_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    # Embeddings
    print(f"Generating embeddings for {len(chunks)} chunks (this may take a while)...")
    texts = [c.text for c in chunks]
    embs = embed_texts(texts)
    print(f"Generated embeddings with shape {embs.shape}")

    # L2-normalize for cosine similarity via inner product
    print("Normalizing embeddings...")
    faiss.normalize_L2(embs)

    dim = embs.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embs)

    print("Saving FAISS index...")
    faiss.write_index(index, str(index_dir / "index.faiss"))


# ---------------
# Retrieval
# ---------------

def load_index(index_dir: Path) -> Tuple[faiss.Index, List[Dict[str, Any]]]:
    meta = json.loads((index_dir / "meta.json").read_text())
    index = faiss.read_index(str(index_dir / "index.faiss"))
    return index, meta


def search(index: faiss.Index, meta: List[Dict[str, Any]], query: str, top_k: int = TOP_K) -> List[Dict[str, Any]]:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")

    q_emb = embed_texts([query])
    faiss.normalize_L2(q_emb)
    D, I = index.search(q_emb, max(top_k * 4, top_k))  # over-retrieve, then MMR

    candidate_indices = [int(i) for i in I[0] if i >= 0 and i < len(meta)]
    if not candidate_indices:
        return []

    candidates = [meta[i] for i in candidate_indices]

    # Use stored embeddings instead of re-embedding candidate text to reduce latency and costs
    if hasattr(index, "reconstruct_batch"):
        cand_vecs = np.array(index.reconstruct_batch(candidate_indices), dtype=np.float32)
    else:  # pragma: no cover - fallback for older FAISS versions
        cand_vecs = np.array([index.reconstruct(i) for i in candidate_indices], dtype=np.float32)

    faiss.normalize_L2(cand_vecs)
    q = q_emb[0]

    def sim(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    selected: List[int] = []
    while len(selected) < min(top_k, len(candidates)):
        best_i, best_score = -1, -1.0
        for i in range(len(candidates)):
            if i in selected:
                continue
            s = sim(q, cand_vecs[i])
            if selected:
                div = max(sim(cand_vecs[i], cand_vecs[j]) for j in selected)
            else:
                div = 0.0
            mmr = MMR_LAMBDA * s - (1 - MMR_LAMBDA) * div
            if mmr > best_score:
                best_score, best_i = mmr, i
        selected.append(best_i)

    return [candidates[i] for i in selected]


# ---------------
# Generation
# ---------------

def answer(query: str, contexts: List[Dict[str, Any]]) -> str:
    client = get_openai_client()

    system = (
        "You are Adriana, an internal AI assistant for Aclarian LLC. "
        "Answer strictly using ONLY the Confluence context provided. "
        "Use a concise, friendly, professional tone aligned with Aclarian’s brand. "
        "Never invent facts—if the answer is not in the context, say you don't know. "
        "Prefer bullet points for steps and lists. "
        "Cite each factual statement inline using the page title in parentheses, e.g., ([Title]). "
        "If a statement draws from multiple pages, include multiple citations."
    )

    context_blocks = []
    for i, c in enumerate(contexts, 1):
        title = c.get("page_title", f"Doc {i}")
        url = c.get("page_url")
        header = f"### {title}\nURL: {url or 'N/A'}\n"
        body = c.get("text", "")
        context_blocks.append(header + body)

    context_str = "\n\n".join(context_blocks)

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Context:\n{context_str}\n\nQuestion: {query}\nAnswer using only the context with citations."},
    ]

    resp = client.chat.completions.create(model=CHAT_MODEL, messages=messages, temperature=0.2)
    return resp.choices[0].message.content or ""


# ---------------
# Pipeline: Build + Ask
# ---------------

def build(zip_path: Path, out_dir: Path) -> None:
    print(f"Parsing Confluence export from {zip_path}...")
    pages = parse_confluence_zip(zip_path)
    print(f"Found {len(pages)} pages")
    chunks: List[DocChunk] = []

    for i, p in enumerate(pages, 1):
        if i % 10 == 0:
            print(f"Processing page {i}/{len(pages)}...")
        text = html_to_text(p["html"])  # storage-format HTML → clean text
        parts = token_chunks(text)
        for n, part in enumerate(parts):
            chunks.append(DocChunk(
                page_id=f"{p['id']}#{n}",
                page_title=p["title"],
                page_url=p.get("url"),
                text=part,
            ))

    if not chunks:
        raise RuntimeError("No content chunks were created. Check your XML export.")

    print(f"Created {len(chunks)} chunks. Building FAISS index...")
    build_faiss(out_dir, chunks)
    print(f"✓ Built index with {len(chunks)} chunks at {out_dir}")


def ask(index_dir: Path, q: str, top_k: int = TOP_K) -> None:
    index, meta = load_index(index_dir)
    ctx = search(index, meta, q, top_k=top_k)
    ans = answer(q, ctx)

    # Pretty print with citations extracted from the answer or add a footer.
    print("\n=== Answer ===\n")
    print(ans)
    print("\n--- Sources ---")
    seen = set()
    for c in ctx:
        t = c.get("page_title")
        u = c.get("page_url") or "(no url in export)"
        key = (t, u)
        if key in seen:
            continue
        seen.add(key)
        print(f"- {t} — {u}")


def ask_api(index_dir: Path, q: str, top_k: int = TOP_K) -> Dict[str, Any]:
    """API-friendly version of ask() that returns structured data instead of printing.
    
    Returns:
        dict with keys:
            - answer: str - The generated answer text
            - sources: List[Dict[str, str]] - List of source pages with 'title' and 'url'
    """
    index, meta = load_index(index_dir)
    ctx = search(index, meta, q, top_k=top_k)
    ans = answer(q, ctx)
    
    # Collect unique sources
    seen = set()
    sources = []
    for c in ctx:
        t = c.get("page_title")
        u = c.get("page_url") or "(no url in export)"
        key = (t, u)
        if key in seen:
            continue
        seen.add(key)
        sources.append({
            "title": t,
            "url": u
        })
    
    return {
        "answer": ans,
        "sources": sources
    }


# ---------------
# CLI
# ---------------

def main():
    ap = argparse.ArgumentParser(description="Confluence → RAG Agent")
    sub = ap.add_subparsers(dest="cmd", required=True)

    b = sub.add_parser("build", help="Build FAISS index from Confluence XML .zip")
    b.add_argument("--zip", required=True, type=Path, help="Path to Confluence space export .zip")
    b.add_argument("--out", required=True, type=Path, help="Directory to write index files")

    a = sub.add_parser("ask", help="Ask a question against an existing index")
    a.add_argument("--index", required=True, type=Path, help="Directory with index.faiss and meta.json")
    a.add_argument("--q", required=True, type=str, help="Your question")
    a.add_argument("--k", type=int, default=TOP_K, help="Top-k results")

    args = ap.parse_args()

    if args.cmd == "build":
        build(args.zip, args.out)
    elif args.cmd == "ask":
        ask(args.index, args.q, top_k=args.k)


if __name__ == "__main__":
    main()
