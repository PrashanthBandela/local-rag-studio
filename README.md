<div align="center">

<h1>Local RAG Studio</h1>

<p>Private, self-hosted PDF assistant. Upload a PDF, index its text locally, and ask questions with an Ollama language model.</p>

<p>
  <img alt="Python 3.14" src="https://img.shields.io/badge/Python-3.14-3776AB?logo=python&logoColor=white">
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white">
  <img alt="Ollama" src="https://img.shields.io/badge/Models-Ollama-black">
  <img alt="Docker Compose" src="https://img.shields.io/badge/Run-Docker%20Compose-2496ED?logo=docker&logoColor=white">
</p>

</div>

> **At a glance:** FastAPI · LlamaIndex · Ollama (`qwen2.5:latest`, `nomic-embed-text`) · Qdrant · Python 3.14 · Docker Compose

## Technologies and tools

| Technology or tool | Use |
| --- | --- |
| Python 3.14, FastAPI, and Uvicorn | Application language, HTTP API, and server. |
| LlamaIndex | PDF text processing, chunking, and retrieval orchestration. |
| pypdf | PDF text extraction. |
| Ollama (`qwen2.5:latest`, `nomic-embed-text`) | Local answer generation and embeddings. |
| Qdrant | Persistent vector storage and similarity search. |
| Docker and Docker Compose | Container builds and service orchestration. |
| HTML, CSS, and JavaScript | Browser-based document and chat interface. |

## Contents

- [What it does](#what-it-does)
- [Prerequisites](#prerequisites)
- [Architecture](#architecture)
- [How the flows work](#how-the-flows-work)
- [Quick start](#quick-start)
- [Local setup](#local-setup)
- [Using the app](#using-the-app)
- [HTTP API](#http-api)
- [Project components](#project-components)
- [Models, indexing, and storage](#models-indexing-and-storage)
- [Configuration and limitations](#configuration-and-limitations)
- [Troubleshooting](#troubleshooting)

## What it does

- Hosts a browser-based document workspace and FastAPI backend.
- Accepts PDF uploads, extracts text, splits it into overlapping chunks, and embeds each chunk.
- Persists vectors and chunk payloads in Qdrant for document-filtered similarity search.
- Uses Ollama for embeddings and answer generation; no hosted AI API is required.
- Supports deleting one document or clearing all document data through the API.

The current implementation accepts **PDF files only**. Text extraction is not OCR: scanned/image-only PDFs may produce no usable text.

## Prerequisites

For the recommended Docker Compose setup:

- Docker Desktop or Docker Engine with Docker Compose v2
- On Windows, Docker Desktop's Linux container engine enabled
- Several gigabytes of free disk space for the Ollama models

For a manual local setup, use Python 3.14, Ollama, and Qdrant. The detailed Windows Qdrant setup and model commands are in [Local setup](#local-setup).

## Architecture

### Docker Compose deployment

```mermaid
flowchart LR
    Browser["Browser"]
    App["RAG app<br/>FastAPI + static UI<br/>:8000"]
    Ollama["Ollama<br/>Qwen 2.5 + nomic-embed-text<br/>:11434"]
    Qdrant["Qdrant<br/>vectors + payloads<br/>:6333"]
    ModelInit["ollama-models<br/>pulls required models"]
    OllamaVol[("ollama_data")]
    QdrantVol[("qdrant_data")]

    Browser -->|"http://localhost:8001"| App
    App -->|"embed + generate"| Ollama
    App -->|"write, search, delete"| Qdrant
    ModelInit -->|"pull models"| Ollama
    Ollama --- OllamaVol
    Qdrant --- QdrantVol
```

Ports exposed on the host are `8001` for the app, `11435` for Ollama, and `6333` for Qdrant. The app talks to Ollama and Qdrant over the private Compose network.

### Local architecture (run services directly on your machine)

```mermaid
flowchart LR
    Browser["Browser"]
    App["RAG app<br/>FastAPI + static UI<br/>localhost:8000"]
    Ollama["Ollama service<br/>localhost:11434"]
    Qdrant["Qdrant service<br/>localhost:6333"]
    Uploads[("Repository uploads/")]
    Models[("Ollama model files<br/>managed by Ollama")]
    Vectors[("Qdrant storage<br/>configured by Qdrant")]

    Browser -->|"http://localhost:8000"| App
    App -->|"embed + generate"| Ollama
    App -->|"write, search, delete"| Qdrant
    App --- Uploads
    Ollama --- Models
    Qdrant --- Vectors
```

In this topology, Python/FastAPI, Ollama, and Qdrant run as processes on the host instead of containers. Configure `OLLAMA_URL` and `QDRANT_URL` as shown in [Local setup](#local-setup). The app listens on port `8000` when started directly.

### Component responsibilities

| Component | Responsibility |
|---|---|
| Browser UI (`static/index.html`) | Upload and select PDFs, submit prompts, display answers, manage theme and document list |
| FastAPI (`app.py`) | HTTP routes, startup checks, PDF ingestion, chat and summary orchestration |
| LlamaIndex | Reads PDF content and divides it into text nodes |
| Ollama | Creates text embeddings and generates model responses |
| Qdrant | Stores vectors and payloads, and returns similar chunks filtered to a document |
| `ollama-models` Compose service | Downloads the configured Ollama models before the app starts |
| Docker named volumes | Persist Ollama model files and Qdrant data across container restarts |

## How the flows work

### Startup and readiness

```mermaid
sequenceDiagram
    participant Compose
    participant Init as ollama-models
    participant Ollama
    participant Qdrant
    participant App as FastAPI app

    Compose->>Ollama: Start service
    Compose->>Qdrant: Start service
    Init->>Ollama: Wait until reachable
    Init->>Ollama: Pull qwen2.5:latest
    Init->>Ollama: Pull nomic-embed-text
    Init-->>Compose: Exit successfully
    Compose->>App: Start after model pull and services
    App->>Qdrant: Retry connection
    App->>Ollama: Generate test embedding
    App->>Qdrant: Create collection if missing
    Note over App: API is ready
```

The app checks Qdrant and verifies the embedding model during startup. The first run downloads model data and can take several minutes.

### PDF ingestion

```mermaid
flowchart TD
    U([User selects PDF]) --> UI[Browser sends multipart upload]
    UI --> API["POST /upload"]
    API --> Save[Save PDF under uploads/]
    Save --> Extract[Extract text from PDF pages]
    Extract --> Split[Split text<br/>800 tokens, 100 overlap]
    Split --> Embed[Embed each non-empty chunk<br/>nomic-embed-text]
    Embed --> Store["Upsert vectors and metadata<br/>into Qdrant"]
    Store --> Result["Return document_id, filename, chunk count"]
```

Each chunk is stored with its vector and payload fields including `document_id`, original filename, stored filename, chunk index, and text.

### Question and answer

```mermaid
flowchart TD
    User([User asks a question]) --> Request["POST /chat"]
    Request --> HasDoc{Document ID supplied?}
    HasDoc -->|No| Direct["Send question to Qwen 2.5"]
    Direct --> Answer([Return generated answer])
    HasDoc -->|Yes| Embed["Embed question<br/>nomic-embed-text"]
    Embed --> Search["Search Qdrant<br/>filter by document_id<br/>up to 8 matches"]
    Search --> Context[Build context from retrieved chunks]
    Context --> Generate["Ask Qwen 2.5 using document context"]
    Generate --> Answer
```

Without a document ID, `/chat` is a general Ollama chat, not a RAG query. With a document ID, the prompt instructs the model to answer only from the selected PDF's retrieved content.

## Quick start

### Start the stack

From the repository root:

```powershell
docker compose config
docker compose up --build
```

When startup and model downloads finish, open:

- **App:** <http://localhost:8001>
- **Health endpoint:** <http://localhost:8001/health>
- **Qdrant dashboard/API:** <http://localhost:6333/dashboard>
- **Ollama API:** <http://localhost:11435>

Upload a PDF in the app to index it. Use the document workspace to select a file and enter a question.

### Useful Compose commands

```powershell
# Run in the background
docker compose up --build -d

# Follow application logs
docker compose logs -f rag

# Inspect service status
docker compose ps

# Stop containers; named model and vector-store volumes remain
docker compose down
```

`docker compose down -v` also removes the named volumes and permanently deletes downloaded Ollama models and Qdrant data.

### Local setup

Use this option if you want to run the Python app, Ollama, and Qdrant directly on your machine instead of using Compose. It requires Python 3.14, [Ollama](https://ollama.com/download) listening on port `11434`, and Qdrant listening on port `6333`.

For a fresh clone, Docker Compose is the portable option: it downloads and runs Qdrant without requiring a separate executable. For a manual Windows setup, download the official **`qdrant-x86_64-pc-windows-msvc.zip`** asset from [Qdrant's latest GitHub release](https://github.com/qdrant/qdrant/releases/latest), then extract it; the archive contains `qdrant.exe`. Keep the executable, `storage`, and `snapshots` outside Git. The repository ignores an optional `local-qdrant/` folder if you choose to unpack Qdrant there.

To start an existing Windows Qdrant installation, enter the path to the folder containing `qdrant.exe`:

```powershell
$qdrantHome = Read-Host "Path to the folder containing qdrant.exe"
$qdrantExe = Join-Path $qdrantHome "qdrant.exe"
if (-not (Test-Path $qdrantExe)) {
    throw "qdrant.exe was not found in $qdrantHome"
}
Start-Process -FilePath $qdrantExe -WorkingDirectory $qdrantHome
```

Then, from the project root, install the app dependencies, download the Ollama models, and start FastAPI:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-docker.txt

ollama pull qwen2.5:latest
ollama pull nomic-embed-text

$env:OLLAMA_URL = "http://localhost:11434"
$env:QDRANT_URL = "http://localhost:6333"
$env:QDRANT_COLLECTION = "rag_documents_v2"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://localhost:8000>. Uploaded PDFs are written to the repository's `uploads/` folder. Qdrant data remains in its configured local storage directory, and Ollama manages its model files independently.

## Using the app

1. Open <http://localhost:8001>.
2. Upload a text-based PDF using the upload control or drop area.
3. Select a document and enter a question, or use one of the suggested prompts.
4. Remove a document from the workspace when it is no longer needed.

The interface includes a document sidebar, selected-document indicator, chat history for the current page session, suggested prompts, status/toast messages, and light/dark theme controls.

## HTTP API

The app is served from the same origin as its API. Interactive API docs are available at <http://localhost:8001/docs>.

| Method | Route | Purpose |
|---|---|---|
| `GET` | `/` | Serve the single-page web UI |
| `GET` | `/health` | Check Qdrant and Ollama embedding connectivity |
| `GET` | `/documents` | List PDF files currently present in the app's `uploads/` directory |
| `POST` | `/upload` | Upload and index a PDF (`multipart/form-data`, field `file`) |
| `POST` | `/chat` | General chat or document-filtered RAG |
| `POST` | `/documents/{document_id}/summary` | Generate a summary from a document's stored chunks |
| `DELETE` | `/documents/{document_id}` | Delete one document's vectors and uploaded file |
| `DELETE` | `/documents` | Delete all document vectors and uploaded PDFs |

### `POST /upload`

Send a PDF using `multipart/form-data`:

```bash
curl -X POST http://localhost:8001/upload \
  -F "file=@./example.pdf"
```

Example response:

```json
{
  "success": true,
  "document_id": "generated-uuid",
  "file_name": "example.pdf",
  "chunks": 12,
  "message": "PDF uploaded and indexed successfully."
}
```

Non-PDF uploads are rejected with HTTP `400`, and PDFs with no extractable text return HTTP `422`. A processing failure returns HTTP `500` and removes the saved upload.

### `POST /chat`

General chat:

```json
{
  "message": "What is a vector database?"
}
```

Document-grounded request:

```json
{
  "message": "What are the main conclusions?",
  "document": "generated-uuid"
}
```

The response contains a `response` string. Document-grounded responses also include the selected `document` ID and the number of retrieved `sources`. General chat returns `"document": null`.

### `POST /documents/{document_id}/summary`

Example:

```bash
curl -X POST http://localhost:8001/documents/generated-uuid/summary
```

Returns a JSON object with the `document` ID and generated `summary`. The implementation reconstructs the document from stored chunks, in chunk order, and limits the summary input to 30,000 characters.

### Document management

```bash
# List files currently in uploads/
curl http://localhost:8001/documents

# Delete one document by the ID returned from /upload
curl -X DELETE http://localhost:8001/documents/generated-uuid

# Delete all indexed documents and uploaded PDFs
curl -X DELETE http://localhost:8001/documents
```

### `GET /health`

The endpoint tests Qdrant connectivity and requests an embedding from Ollama. On success it returns `status`, `qdrant`, `ollama`, `collection`, and `embedding_dimension`. On dependency failure it returns `status: "error"` and an error message.

## Project components

```text
local-rag-studio/
├── app.py                    # FastAPI app, startup checks, ingestion, retrieval, chat, summary
├── docker-compose.yml        # Ollama, model-pull job, Qdrant, and app services
├── Dockerfile                # Python 3.14 app image
├── requirements-docker.txt   # Runtime dependencies installed in the app image
├── requirements.txt          # Expanded Python environment and development/test packages
├── test_rag.py               # Standalone Ollama + LlamaIndex smoke-test script
├── services/
│   ├── document_service.py   # Helper to create LlamaIndex Documents from page data
│   └── pdf_service.py        # Helper to extract text page-by-page with pypdf
├── static/
│   └── index.html            # Self-contained HTML, CSS, and JavaScript frontend
├── uploads/                  # Created at runtime; uploaded PDFs (not checked into Git)
└── .gitignore                # Ignores local environments, caches, and uploaded files
```

`app.py` currently performs PDF extraction and indexing directly; the `services/` helpers are separate utilities and are not imported by the main route implementation.

## Models, indexing, and storage

| Setting | Current value |
|---|---|
| Chat/generation model | `qwen2.5:latest` |
| Embedding model | `nomic-embed-text` |
| Qdrant collection | `rag_documents_v2` |
| Vector distance | Cosine |
| Chunk size | 800 |
| Chunk overlap | 100 |
| Retrieval count | Up to 8 chunks per document question |

> **Model quality and performance:** `qwen2.5` is the basic default model. A higher-end LLM may produce better results, but can use more system resources and slow response times. Performance depends on the model and its parameter values.

The embedding dimension is detected from a startup test embedding and used when creating the Qdrant collection.

### Persistence notes

- `ollama_data` persists downloaded Ollama models.
- `qdrant_data` persists indexed vectors and their payloads.
- Compose mounts `uploads/` from the repository to `/app/uploads`, so uploaded PDFs persist when the app container is recreated. The folder is excluded from Git; back it up separately if the originals must be retained.
- Local uploads are excluded from Git by `.gitignore`.

## Configuration and limitations

- `OLLAMA_URL`, `QDRANT_URL`, and `QDRANT_COLLECTION` can be set in the environment. The defaults target the Docker Compose service names and collection.
- Model names and chunk settings are constants in `app.py`.
- PDFs must contain extractable text. OCR, file size limits, authentication, and multi-user isolation are not implemented.
- The default Qdrant and Ollama ports are published on the host without authentication. Keep the stack on a trusted machine/network; do not expose these ports publicly as configured.
- The web UI keeps its uploaded-file list in browser memory. Reloading the page clears that list; `GET /documents` only reports files physically present in `uploads/`.

## Troubleshooting

**The app does not start or reports that Qdrant is unavailable**

```powershell
docker compose ps
docker compose logs -f qdrant
docker compose logs -f rag
```

Wait for the Qdrant service to become ready; the app retries its connection during startup.

**Ollama models are still downloading**

```powershell
docker compose logs -f ollama-models
docker compose logs -f ollama
```

The app waits for the embedding model. Allow the initial download to finish before expecting the app to become ready.

**A PDF uploads but has no useful content**

Confirm that the PDF contains selectable text. Scanned pages require OCR, which is not included.

**The app cannot be reached**

Check that Docker is running and that host port `8001` is available. The Compose app is exposed at <http://localhost:8001>, while its container listens internally on port `8000`.
