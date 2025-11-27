#!/bin/bash
# Install all required dependencies for the Confluence RAG Agent

echo "Installing dependencies..."
pip3 install --upgrade pip
pip3 install beautifulsoup4 lxml numpy faiss-cpu openai tiktoken

echo ""
echo "Verifying installations..."
python3 -c "import bs4; print('✓ beautifulsoup4')"
python3 -c "import lxml; print('✓ lxml')"
python3 -c "import numpy; print('✓ numpy')"
python3 -c "import faiss; print('✓ faiss')"
python3 -c "import openai; print('✓ openai')"
python3 -c "import tiktoken; print('✓ tiktoken')"

echo ""
echo "✅ All dependencies should now be installed!"

