# AI Knowledge Base Chatbot (RAG)

A local Retrieval-Augmented Generation (RAG) chatbot for querying your own documents.

This project was built as an MVP for portfolio/demo use, with a simple UI and local-first defaults:
- Upload `PDF`, `DOCX`, or `TXT` files
- Index content into a persistent Chroma vector store
- Ask questions and get answers grounded in retrieved document chunks
- Run with local Ollama models by default (no API tokens required)

## How It Works

1. A document is uploaded through the UI.
2. Text is extracted and split into chunks.
3. Embeddings are generated.
4. Chunks + embeddings are stored in Chroma.
5. On each question, relevant chunks are retrieved and sent to the chat model as context.

## Tech Stack

- Backend: FastAPI
- Frontend: Streamlit
- Vector DB: Chroma (persisted on disk)
- LLM/Embeddings (default): Ollama
- Optional provider: OpenAI

## Project Structure

```text
backend/
  main.py
  config.py
  schemas.py
  services/rag_service.py
frontend/
  streamlit_app.py
storage/
  uploads/        # auto-created
  chroma/         # auto-created
  documents.json  # document registry
```

## Requirements

- Python 3.10+
- Ollama installed: https://ollama.com/download

## Setup

1. Create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Create the environment file:

```powershell
Copy-Item .env.example .env
```

4. Download Ollama models (one-time):

```powershell
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

## Run Locally

1. Start Ollama.
2. Start the backend:

```powershell
uvicorn backend.main:app --reload
```

3. In another terminal, start the frontend:

```powershell
streamlit run frontend/streamlit_app.py
```

4. Open:
- Frontend: `http://localhost:8501`
- API docs: `http://localhost:8000/docs`

## Key Configuration

Default (`.env`):
- `LLM_PROVIDER=ollama`
- `OLLAMA_BASE_URL=http://127.0.0.1:11434`
- `OLLAMA_CHAT_MODEL=llama3.2:3b`
- `OLLAMA_EMBEDDING_MODEL=nomic-embed-text`

Optional OpenAI mode:
- `LLM_PROVIDER=openai`
- `OPENAI_API_KEY=your_key_here`
- `OPENAI_CHAT_MODEL=gpt-4o-mini`
- `OPENAI_EMBEDDING_MODEL=text-embedding-3-small`

## API Endpoints

- `GET /health`
- `GET /api/documents`
- `POST /api/documents/upload`
- `POST /api/chat`

## Notes

- Current prompts/UI messages are in Portuguese, while code/docs are now in English.
- If you change the embedding model/provider after indexing documents, clear and rebuild the index:
  - `storage/chroma/`
  - `storage/documents.json`
