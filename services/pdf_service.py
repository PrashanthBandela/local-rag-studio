from pathlib import Path
from pypdf import PdfReader


def extract_pdf_text(file_path: str):
    """
    Extract text from a PDF.

    Returns:
        list[dict]: One entry per page containing page number and text.
    """

    pdf_path = Path(file_path)

    reader = PdfReader(str(pdf_path))

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""

        text = text.strip()

        if text:
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages