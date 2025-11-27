# Confluence RAG Agent

A simple RAG (Retrieval-Augmented Generation) agent that answers questions from your Confluence space export.

## Setup

1. **Install dependencies:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
   
   Or install manually:
   ```bash
   pip install beautifulsoup4 lxml numpy faiss-cpu openai tiktoken fastapi uvicorn jinja2
   ```

2. **API Key:**
   - Your API key is already saved in `.env`
   - The script automatically loads it

## Usage

### 1. Build the Index (First Time)

```bash
python3 script.py build --zip Confluence-export-space-wl.zip --out ./index
```

This will:
- Parse your Confluence export
- Extract and chunk all pages
- Generate embeddings
- Build a FAISS vector index

**Note:** This may take several minutes depending on the size of your export.

### 2. Ask Questions

#### Web Interface (Recommended)
Start the web server:
```bash
uvicorn app:app --reload
```

Then open your browser to `http://localhost:8000` and ask questions through the web interface.

The web interface provides:
- Clean, modern UI
- Real-time question answering
- Source citations with links
- Markdown-formatted answers

#### Interactive CLI Mode
```bash
python3 ask.py
```

This starts an interactive session where you can ask multiple questions. Type `exit` or `quit` to stop.

#### Command Line Mode
```bash
python3 script.py ask --index ./index --q "Your question here"
```

**Examples:**
```bash
# Single question
python3 script.py ask --index ./index --q "How do we deploy the application?"

# With custom top-k results
python3 script.py ask --index ./index --q "What is our onboarding process?" --k 10
```

## How It Works

1. **Build Phase:** Parses your Confluence XML export, chunks the content, and creates embeddings using OpenAI's API
2. **Query Phase:** 
   - Embeds your question
   - Searches the FAISS index for relevant chunks
   - Uses MMR (Maximal Marginal Relevance) to reduce redundancy
   - Generates an answer using GPT with citations

## Files

- `script.py` - Main RAG agent script
- `app.py` - FastAPI web application
- `ask.py` - Interactive CLI question interface
- `templates/index.html` - Web interface HTML template
- `.env` - Your OpenAI API key (already configured)
- `index/` - Generated index files (created after build)
  - `index.faiss` - Vector index
  - `meta.json` - Chunk metadata

## Notes

- The index is built locally and stays on your machine
- API calls are only made for embeddings and chat responses
- Citations include page titles from your Confluence export

