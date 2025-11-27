#!/usr/bin/env python3
"""
FastAPI web interface for the Confluence RAG Agent.
Run with: uvicorn app:app --reload
"""
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse
from starlette.templating import Jinja2Templates
from pydantic import BaseModel, Field
from pathlib import Path
import script

app = FastAPI(title="Confluence RAG Agent", description="Ask questions about your Confluence content")

# Setup templates
templates = Jinja2Templates(directory="templates")

# Global index state (loaded at startup)
index_dir = Path("./index")
_index = None
_meta = None


class QuestionRequest(BaseModel):
    question: str
    top_k: int = Field(default=6, ge=1, le=50)


class QuestionResponse(BaseModel):
    answer: str
    sources: list[dict]


@app.on_event("startup")
async def load_index_on_startup():
    """Load the FAISS index and metadata at startup for better performance."""
    global _index, _meta
    try:
        if index_dir.exists() and (index_dir / "index.faiss").exists() and (index_dir / "meta.json").exists():
            _index, _meta = script.load_index(index_dir)
            print(f"✓ Loaded index from {index_dir}")
        else:
            print(f"⚠️  Warning: Index files not found at {index_dir}")
            if index_dir.exists():
                files = list(index_dir.glob("*"))
                print(f"   Found files: {[f.name for f in files]}")
            print("   Please build the index first using: python3 script.py build --zip <zip-file> --out ./index")
            print("   The index will be loaded automatically when ready.")
    except Exception as e:
        print(f"⚠️  Warning: Could not load index: {e}")
        print("   The index will be loaded on first request when ready.")


@app.get("/", response_class=HTMLResponse)
async def read_root(request: Request):
    """Serve the main HTML interface."""
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/api/ask", response_model=QuestionResponse)
async def ask_question(req: QuestionRequest):
    """Ask a question and get an answer with sources."""
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    if req.top_k < 1:
        raise HTTPException(status_code=400, detail="top_k must be at least 1")
    
    # Load index if not already loaded
    global _index, _meta
    if _index is None or _meta is None:
        if not index_dir.exists():
            raise HTTPException(
                status_code=503,
                detail="Index directory not found. Please build the index first using: python3 script.py build --zip <zip-file> --out ./index"
            )
        if not (index_dir / "index.faiss").exists():
            raise HTTPException(
                status_code=503,
                detail="Index file not found. The build process may still be running. Please wait for it to complete or run: python3 script.py build --zip <zip-file> --out ./index"
            )
        try:
            _index, _meta = script.load_index(index_dir)
        except FileNotFoundError as e:
            raise HTTPException(
                status_code=503,
                detail=f"Index file not found: {str(e)}. Please build the index first using: python3 script.py build --zip <zip-file> --out ./index"
            )
        except Exception as e:
            raise HTTPException(
                status_code=503,
                detail=f"Failed to load index: {str(e)}. Please rebuild the index."
            )
    
    try:
        # Use the search and answer functions directly for better control
        ctx = script.search(_index, _meta, req.question, top_k=req.top_k)
        ans = script.answer(req.question, ctx)
        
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
        
        return QuestionResponse(answer=ans, sources=sources)
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error processing question: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    print("Starting server at http://127.0.0.1:8000")
    print("Press Ctrl+C to stop")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="info")

