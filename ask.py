#!/usr/bin/env python3
"""
Interactive question-answering interface for the Confluence RAG agent.
Usage: python3 ask.py
"""
import sys
from pathlib import Path
import script

def main():
    index_dir = Path("./index")
    
    if not index_dir.exists():
        print("❌ Index directory not found!")
        print("Please run the build command first:")
        print("  python3 script.py build --zip <your-zip-file> --out ./index")
        sys.exit(1)
    
    print("=" * 60)
    print("🤖 Confluence RAG Agent - Question Interface")
    print("=" * 60)
    print(f"Using index: {index_dir}")
    print("\nType your questions below. Type 'exit' or 'quit' to stop.\n")
    
    while True:
        try:
            question = input("💬 Your question: ").strip()
            
            if question.lower() in ['exit', 'quit', 'q']:
                print("\n👋 Goodbye!")
                break
            
            if not question:
                continue
            
            print("\n🔍 Searching and generating answer...\n")
            script.ask(index_dir, question)
            print("\n" + "-" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\n👋 Goodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}\n")
            print("-" * 60 + "\n")

if __name__ == "__main__":
    main()


