# Modular RAG Agent with FastAPI

This project is a highly modularized RAG (Retrieval-Augmented Generation) system built with FastAPI and LangGraph. It allows for dynamic ingestion of multiple PDFs, automated web parsing, and real-time internet searching.

## Key Features

- **Modular Architecture**: Separated into `core`, `services`, `models`, and `tools` for better maintainability.
- **FastAPI Endpoints**:
    - `POST /index/pdfs`: Upload and index multiple PDF files simultaneously.
    - `POST /index/url`: Manually trigger indexing of a specific webpage.
    - `POST /chat`: Interact with the AI agent.
- **Automated Web Parsing**: Uses `pymupdf4llm` for PDFs (preserving Markdown structure) and `WebBaseLoader` with `BeautifulSoup` for clean web content extraction.
- **Intelligent Agent (ReAct)**:
    - Automatically searches the internet if local context is insufficient.
    - Can visit specific URLs provided by the user or found during search.
    - Manages its own "browsing" and "indexing" logic.
- **Local Ollama Models**:
    - Uses `gemma4` for chat and multimodal/video answers.
    - Uses `all-minilm` for lightweight local text embeddings.

## Project Structure

```text
rag-agent/app/
├── api/            # Future API route versioning
├── core/           # Configuration and Vector Store initialization
├── models/         # Pydantic schemas for request/response
├── services/       # Business logic (PDF processing, Web searching, Agent management)
├── tools/          # LangChain tools for the agent
└── main.py         # FastAPI application entry point
```

## Setup

1.  **Install Dependencies**:
    ```bash
    pip install uv
    uv sync
    .venv/Scripts/activate
    ```

2.  **Install Ollama Models**:
    Install Ollama, make sure it is running, then pull the local models:
    ```bash
    ollama pull gemma4
    ollama pull all-minilm
    ```

3.  **Environment Variables**:
    Create a `.env` file in the root directory:
    ```env
    USER_AGENT=Mozilla/5.0 (Windows NT 10.0; Win64; x64)
    OLLAMA_BASE_URL=http://localhost:11434
    FRONTEND_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
    REQUEST_TIMEOUT_SECONDS=300
    CHROMA_DB_DIR=./chroma_db
    COLLECTION_NAME=modular_rag_local
    MODEL_NAME=gemma4
    VISION_MODEL_NAME=gemma4
    EMBEDDING_MODEL_NAME=all-minilm
    ```

    If you previously indexed documents with OpenAI embeddings, re-index them into a new collection or clear the old Chroma collection. OpenAI embeddings and `all-minilm` embeddings use different vector dimensions.

4.  **Run the Server**:
    ```bash
    python -m app.main
    ```

## Usage Examples

### 1. Uploading PDFs
Use an API client like Postman or `curl` to send multiple files:
```bash
curl -X POST "http://localhost:8000/index/pdfs" -F "files=@doc1.pdf" -F "files=@doc2.pdf"
```

### 2. Chatting with the Agent
The agent will decide whether to use local documents or the web:
```bash
curl -X POST "http://localhost:8000/chat" \
     -H "Content-Type: application/json" \
     -d '{"message": "What does the uploaded PDF say about the project timeline?"}'
```

### 3. Automated Web Access
Ask the agent to look at a specific site:
```json
{
  "message": "Can you check https://example.com and summarize their latest news?"
}
```
The agent will use the `browse_webpage` tool, parse the HTML automatically, and provide a summary.
