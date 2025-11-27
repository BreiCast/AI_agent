# Starting the Web Server

## Quick Start

1. **Make sure dependencies are installed:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Start the server (choose one method):**

   **Method 1: Using uvicorn directly (recommended)**
   ```bash
   uvicorn app:app --reload --host 127.0.0.1 --port 8000
   ```

   **Method 2: Using Python**
   ```bash
   python3 app.py
   ```

   **Method 3: Using the helper script**
   ```bash
   python3 run_server.py
   ```

3. **Open your browser:**
   - Go to: `http://localhost:8000` or `http://127.0.0.1:8000`

## Troubleshooting

### "Module not found" errors
```bash
pip install fastapi uvicorn[standard] jinja2
```

### "Address already in use" error
- Another process is using port 8000
- Change the port: `uvicorn app:app --port 8001`
- Or find and kill the process using port 8000

### "Index not found" error
- Make sure you've built the index first:
  ```bash
  python3 script.py build --zip Confluence-export-space-wl.zip --out ./index
  ```

### Server starts but page doesn't load
- Check that `templates/index.html` exists
- Check the terminal for error messages
- Try accessing: `http://127.0.0.1:8000/docs` (FastAPI docs)

### Check if server is running
```bash
curl http://localhost:8000
# or
open http://localhost:8000
```

