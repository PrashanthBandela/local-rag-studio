import os
import shutil
import uuid
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    VectorParams,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
)

from llama_index.core import SimpleDirectoryReader
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.ollama import OllamaEmbedding
from llama_index.llms.ollama import Ollama


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

STATIC_DIR = BASE_DIR / "static"
UPLOAD_DIR = BASE_DIR / "uploads"

UPLOAD_DIR.mkdir(exist_ok=True)
STATIC_DIR.mkdir(exist_ok=True)


# ============================================================
# OLLAMA CONFIGURATION
# ============================================================

# IMPORTANT:
# When running inside Docker, use the Docker service name.
OLLAMA_URL = os.getenv(
    "OLLAMA_URL",
    "http://ollama:11434",
)

LLM_MODEL = "qwen2.5:latest"

EMBEDDING_MODEL = "nomic-embed-text"


# ============================================================
# QDRANT CONFIGURATION
# ============================================================

# IMPORTANT:
# When running inside Docker, use the Docker service name.
QDRANT_URL = os.getenv(
    "QDRANT_URL",
    "http://qdrant:6333",
)

COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION",
    "rag_documents_v2",
)


# ============================================================
# CHUNKING
# ============================================================

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


# ============================================================
# FASTAPI
# ============================================================

app = FastAPI(
    title="Local RAG Studio",
    version="1.0.0",
)


# ============================================================
# QDRANT CLIENT
# ============================================================

print("=" * 60)
print("Starting Local RAG application")
print("=" * 60)

print()
print("Qdrant URL:")
print(QDRANT_URL)

print("Ollama URL:")
print(OLLAMA_URL)

print()


# ------------------------------------------------------------
# Create Qdrant client
# ------------------------------------------------------------

qdrant_client = QdrantClient(
    url=QDRANT_URL,
    check_compatibility=False,
)


# ------------------------------------------------------------
# Wait for Qdrant
# ------------------------------------------------------------

def wait_for_qdrant(
        retries: int = 20,
        delay: int = 3,
):

    print("Connecting to Qdrant...")

    for attempt in range(1, retries + 1):

        try:

            qdrant_client.get_collections()

            print(
                f"Qdrant connected successfully "
                f"on attempt {attempt}."
            )

            return

        except Exception as exc:

            print(
                f"Qdrant not ready "
                f"(attempt {attempt}/{retries})"
            )

            print(
                f"Error: {exc}"
            )

            if attempt < retries:

                print(
                    f"Waiting {delay} seconds..."
                )

                time.sleep(delay)

            else:

                print(
                    "Qdrant connection failed "
                    "after all retries."
                )

                raise


wait_for_qdrant()


# ============================================================
# OLLAMA CLIENTS
# ============================================================

print()
print("Initializing Ollama...")


llm = Ollama(
    model=LLM_MODEL,
    base_url=OLLAMA_URL,
    request_timeout=300.0,
)


embedding_model = OllamaEmbedding(
    model_name=EMBEDDING_MODEL,
    base_url=OLLAMA_URL,
)


# ============================================================
# WAIT FOR OLLAMA
# ============================================================

def wait_for_ollama(
        retries: int = 20,
        delay: int = 5,
):

    print(
        f"Checking Ollama model: "
        f"{EMBEDDING_MODEL}"
    )

    for attempt in range(1, retries + 1):

        try:

            # Generate a small embedding.
            # This verifies both:
            #
            # 1. Ollama is reachable
            # 2. Embedding model is available

            embedding = (
                embedding_model.get_text_embedding(
                    "test"
                )
            )

            if not embedding:

                raise Exception(
                    "Empty embedding returned."
                )

            print(
                "Ollama embedding model is ready."
            )

            print(
                f"Embedding dimension: "
                f"{len(embedding)}"
            )

            return len(embedding)

        except Exception as exc:

            print(
                f"Ollama not ready "
                f"(attempt {attempt}/{retries})"
            )

            print(
                f"Error: {exc}"
            )

            if attempt < retries:

                print(
                    f"Waiting {delay} seconds..."
                )

                time.sleep(delay)

            else:

                print(
                    "Ollama connection/model "
                    "check failed."
                )

                raise


EMBEDDING_DIMENSION = wait_for_ollama()


# ============================================================
# CREATE QDRANT COLLECTION
# ============================================================

def ensure_collection():

    print()
    print(
        f"Checking Qdrant collection: "
        f"{COLLECTION_NAME}"
    )

    collections = (
        qdrant_client.get_collections()
    )

    collection_names = [

        collection.name

        for collection
        in collections.collections
    ]


    if COLLECTION_NAME not in collection_names:

        print(
            f"Creating Qdrant collection: "
            f"{COLLECTION_NAME}"
        )

        print(
            f"Vector dimension: "
            f"{EMBEDDING_DIMENSION}"
        )

        qdrant_client.create_collection(

            collection_name=
            COLLECTION_NAME,

            vectors_config=
            VectorParams(

                size=
                EMBEDDING_DIMENSION,

                distance=
                Distance.COSINE,
            ),
        )

        print(
            "Qdrant collection created."
        )

    else:

        print(
            f"Qdrant collection already exists: "
            f"{COLLECTION_NAME}"
        )


ensure_collection()


print()
print("=" * 60)
print("RAG index ready.")
print("=" * 60)
print()


# ============================================================
# DATA MODELS
# ============================================================

class ChatRequest(BaseModel):

    message: str

    document: Optional[str] = None


# ============================================================
# FRONTEND
# ============================================================

@app.get("/")
def home():

    index_file = STATIC_DIR / "index.html"

    if not index_file.exists():

        return {
            "message":
                "Local RAG Studio API is running."
        }

    return FileResponse(index_file)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/health")
def health():

    try:

        # Verify Qdrant

        qdrant_client.get_collections()


        # Verify Ollama embedding

        embedding_model.get_text_embedding(
            "health check"
        )


        return {

            "status":
                "ok",

            "qdrant":
                "connected",

            "ollama":
                "connected",

            "collection":
                COLLECTION_NAME,

            "embedding_dimension":
                EMBEDDING_DIMENSION,
        }


    except Exception as exc:

        return {

            "status":
                "error",

            "error":
                str(exc),
        }


# ============================================================
# LIST DOCUMENTS
# ============================================================

@app.get("/documents")
def list_documents():

    files = []

    for file in UPLOAD_DIR.iterdir():

        if file.is_file():

            files.append(

                {
                    "name":
                        file.name,

                    "size":
                        file.stat().st_size,
                }
            )

    return {

        "documents":
            files
    }


# ============================================================
# PDF UPLOAD
# ============================================================

@app.post("/upload")
async def upload_file(
        file: UploadFile = File(...)
):

    if not file.filename:

        raise HTTPException(

            status_code=400,

            detail=
            "No file selected.",
        )


    if not file.filename.lower().endswith(".pdf"):

        raise HTTPException(

            status_code=400,

            detail=
            "Only PDF files are supported.",
        )


    # --------------------------------------------------------
    # Create safe filename
    # --------------------------------------------------------

    original_filename = Path(
        file.filename
    ).name

    document_id = str(
        uuid.uuid4()
    )

    stored_filename = (
        f"{document_id}_{original_filename}"
    )

    file_path = (
            UPLOAD_DIR /
            stored_filename
    )


    # --------------------------------------------------------
    # Save PDF
    # --------------------------------------------------------

    with open(
            file_path,
            "wb"
    ) as buffer:

        shutil.copyfileobj(
            file.file,
            buffer,
        )


    print(
        f"PDF uploaded: "
        f"{original_filename}"
    )


    try:

        # ----------------------------------------------------
        # Extract PDF text
        # ----------------------------------------------------

        documents = (
            SimpleDirectoryReader(
                input_files=[
                    str(file_path)
                ]
            ).load_data()
        )


        if not documents:

            raise Exception(
                "No readable text found in PDF."
            )


        # ----------------------------------------------------
        # Split into chunks
        # ----------------------------------------------------

        splitter = SentenceSplitter(

            chunk_size=
            CHUNK_SIZE,

            chunk_overlap=
            CHUNK_OVERLAP,
        )


        nodes = (
            splitter.get_nodes_from_documents(
                documents
            )
        )


        print(
            f"Created {len(nodes)} chunks."
        )


        # ----------------------------------------------------
        # Generate embeddings
        # ----------------------------------------------------

        points = []


        for index, node in enumerate(nodes):

            text = node.get_content()


            if not text.strip():

                continue


            embedding = (
                embedding_model
                .get_text_embedding(
                    text
                )
            )


            payload = {

                "document_id":
                    document_id,

                "file_name":
                    original_filename,

                "stored_filename":
                    stored_filename,

                "chunk_index":
                    index,

                "text":
                    text,
            }


            point = PointStruct(

                id=
                str(uuid.uuid4()),

                vector=
                embedding,

                payload=
                payload,
            )


            points.append(
                point
            )

        if not points:
            raise HTTPException(
                status_code=422,
                detail="No readable text found in PDF.",
            )


        # ----------------------------------------------------
        # Insert into Qdrant
        # ----------------------------------------------------

        if points:

            qdrant_client.upsert(

                collection_name=
                COLLECTION_NAME,

                points=
                points,
            )


        print(
            f"Stored {len(points)} chunks "
            f"in Qdrant."
        )


        return {

            "success":
                True,

            "document_id":
                document_id,

            "file_name":
                original_filename,

            "chunks":
                len(points),

            "message":
                "PDF uploaded and indexed successfully.",
        }


    except HTTPException:
        if file_path.exists():
            file_path.unlink()
        raise

    except Exception as exc:

        # Remove file if processing failed

        if file_path.exists():

            file_path.unlink()


        print(
            f"PDF processing failed: {exc}"
        )


        raise HTTPException(

            status_code=500,

            detail=
            str(exc),
        )


# ============================================================
# DELETE DOCUMENT
# ============================================================

@app.delete(
    "/documents/{document_id}"
)
def delete_document(
        document_id: str
):

    try:

        document_filter = Filter(

            must=[

                FieldCondition(

                    key=
                    "document_id",

                    match=
                    MatchValue(
                        value=
                        document_id
                    ),
                )
            ]
        )


        # ----------------------------------------------------
        # Delete Qdrant vectors
        # ----------------------------------------------------

        qdrant_client.delete(

            collection_name=
            COLLECTION_NAME,

            points_selector=
            document_filter,
        )


        # ----------------------------------------------------
        # Delete physical PDF
        # ----------------------------------------------------

        deleted_files = []


        for file in UPLOAD_DIR.iterdir():

            if (

                    file.is_file()

                    and

                    file.name.startswith(
                        document_id + "_"
                    )

            ):

                file.unlink()

                deleted_files.append(
                    file.name
                )


        return {

            "success":
                True,

            "document_id":
                document_id,

            "deleted_files":
                deleted_files,
        }


    except Exception as exc:

        raise HTTPException(

            status_code=500,

            detail=
            str(exc),
        )


# ============================================================
# SEARCH DOCUMENT
# ============================================================

def search_document(
        question: str,
        document_id: str,
        top_k: int = 6,
):

    # --------------------------------------------------------
    # Embed question
    # --------------------------------------------------------

    query_embedding = (

        embedding_model
        .get_text_embedding(
            question
        )
    )


    # --------------------------------------------------------
    # Filter by document
    # --------------------------------------------------------

    document_filter = Filter(

        must=[

            FieldCondition(

                key=
                "document_id",

                match=
                MatchValue(
                    value=
                    document_id
                ),
            )
        ]
    )


    # --------------------------------------------------------
    # Search Qdrant
    # --------------------------------------------------------

    results = qdrant_client.search(

        collection_name=
        COLLECTION_NAME,

        query_vector=
        query_embedding,

        query_filter=
        document_filter,

        limit=
        top_k,

        with_payload=
        True,
    )


    return results


# ============================================================
# BUILD CONTEXT
# ============================================================

def build_context(results):

    context_parts = []


    for result in results:

        payload = (
                result.payload or {}
        )


        text = payload.get(
            "text",
            ""
        )


        if not text:

            continue


        file_name = payload.get(
            "file_name",
            "Unknown document"
        )


        chunk_index = payload.get(
            "chunk_index",
            0
        )


        context_parts.append(

            f"""
SOURCE: {file_name}
CHUNK: {chunk_index}

{text}
"""
        )


    return "\n".join(
        context_parts
    )


# ============================================================
# CHAT / RAG
# ============================================================

@app.post("/chat")
def chat(
        request: ChatRequest
):

    question = (
        request.message.strip()
    )

    document_id = request.document


    if not question:

        raise HTTPException(

            status_code=400,

            detail=
            "Question cannot be empty.",
        )


    # --------------------------------------------------------
    # General question
    # --------------------------------------------------------

    if not document_id:

        print(
            f"General question: "
            f"{question}"
        )


        try:

            response = llm.complete(
                question
            )


            return {

                "response":
                    str(response),

                "document":
                    None,
            }


        except Exception as exc:

            print(
                f"Ollama error: {exc}"
            )


            raise HTTPException(

                status_code=500,

                detail=
                str(exc),
            )


    # --------------------------------------------------------
    # Document-specific RAG
    # --------------------------------------------------------

    print(
        f"Question: {question}"
    )

    print(
        f"Searching document: "
        f"{document_id}"
    )


    try:

        results = search_document(

            question=
            question,

            document_id=
            document_id,

            top_k=
            8,
        )


        if not results:

            return {

                "response":
                    "I could not find relevant "
                    "information in the selected "
                    "document.",

                "document":
                    document_id,
            }


        # ----------------------------------------------------
        # Build context
        # ----------------------------------------------------

        context = build_context(
            results
        )


        # ----------------------------------------------------
        # Prompt
        # ----------------------------------------------------

        prompt = f"""
You are a private local AI assistant.

You must answer the user's question using ONLY
the information contained in the provided document
context.

Do not use outside knowledge.

If the answer cannot be found in the document,
say clearly:

"I could not find this information in the selected document."

Selected document:
{document_id}

Document context:
----------------
{context}
----------------

User question:
{question}

Answer clearly and accurately.
"""


        # ----------------------------------------------------
        # Ask Ollama
        # ----------------------------------------------------

        response = llm.complete(
            prompt
        )


        return {

            "response":
                str(response),

            "document":
                document_id,

            "sources":
                len(results),
        }


    except Exception as exc:

        print(
            f"Chat error: {exc}"
        )


        raise HTTPException(

            status_code=500,

            detail=
            str(exc),
        )


# ============================================================
# SUMMARY
# ============================================================

@app.post(
    "/documents/{document_id}/summary"
)
def summarize_document(
        document_id: str
):

    print(
        f"Generating summary for: "
        f"{document_id}"
    )


    try:

        # ----------------------------------------------------
        # Retrieve document chunks
        # ----------------------------------------------------

        document_filter = Filter(

            must=[

                FieldCondition(

                    key=
                    "document_id",

                    match=
                    MatchValue(
                        value=
                        document_id
                    ),
                )
            ]
        )


        results, _ = (

            qdrant_client.scroll(

                collection_name=
                COLLECTION_NAME,

                scroll_filter=
                document_filter,

                limit=
                100,

                with_payload=
                True,
            )
        )


        if not results:

            raise HTTPException(

                status_code=404,

                detail=
                "Document not found.",
            )


        # ----------------------------------------------------
        # Sort chunks
        # ----------------------------------------------------

        results.sort(

            key=lambda point:

            point.payload.get(
                "chunk_index",
                0
            )
        )


        # ----------------------------------------------------
        # Build document
        # ----------------------------------------------------

        text_parts = []


        for point in results:

            payload = (
                    point.payload or {}
            )


            text = payload.get(
                "text",
                ""
            )


            if text:

                text_parts.append(
                    text
                )


        full_text = "\n\n".join(
            text_parts
        )


        # ----------------------------------------------------
        # Limit context
        # ----------------------------------------------------

        max_chars = 30000


        if len(full_text) > max_chars:

            full_text = (
                full_text[:max_chars]
            )


        # ----------------------------------------------------
        # Summary prompt
        # ----------------------------------------------------

        prompt = f"""
You are a document analysis assistant.

Create a useful summary of the following document.

Include:

1. Executive summary
2. Main topics
3. Important points
4. Important facts or numbers
5. Key conclusions
6. Action items, if present

Do not invent information.

Only use the document content.

DOCUMENT:

{full_text}
"""


        response = llm.complete(
            prompt
        )


        return {

            "document":
                document_id,

            "summary":
                str(response),
        }


    except HTTPException:

        raise


    except Exception as exc:

        print(
            f"Summary error: {exc}"
        )


        raise HTTPException(

            status_code=500,

            detail=
            str(exc),
        )


# ============================================================
# DELETE ALL DOCUMENTS
# ============================================================

@app.delete("/documents")
def delete_all_documents():

    try:

        # ----------------------------------------------------
        # Delete collection
        # ----------------------------------------------------

        collections = (
            qdrant_client
            .get_collections()
        )


        collection_names = [

            collection.name

            for collection
            in collections.collections
        ]


        if (
                COLLECTION_NAME
                in collection_names
        ):

            qdrant_client.delete_collection(
                COLLECTION_NAME
            )


        # ----------------------------------------------------
        # Recreate collection
        # ----------------------------------------------------

        ensure_collection()


        # ----------------------------------------------------
        # Delete uploaded PDFs
        # ----------------------------------------------------

        for file in UPLOAD_DIR.iterdir():

            if file.is_file():

                file.unlink()


        return {

            "success":
                True,

            "message":
                "All documents deleted.",
        }


    except Exception as exc:

        raise HTTPException(

            status_code=500,

            detail=
            str(exc),
        )


# ============================================================
# LOCAL DEVELOPMENT
# ============================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        "app:app",

        host=
        "0.0.0.0",

        port=
        8000,

        reload=
        False,
    )