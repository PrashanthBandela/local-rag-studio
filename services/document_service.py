import uuid

from llama_index.core import Document


def create_documents(file_name: str, pages: list[dict]):
    """
    Convert extracted PDF pages into LlamaIndex Documents.
    """

    document_id = str(uuid.uuid4())

    documents = []

    for page in pages:

        document = Document(
            text=page["text"],
            metadata={
                "document_id": document_id,
                "file_name": file_name,
                "page": page["page"],
            }
        )

        documents.append(document)

    return document_id, documents