from __future__ import annotations

from io import BytesIO


def extract_pdf_text(file_bytes: bytes, max_chars: int = 20000) -> str:
    """Extract bounded text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF support requires the 'pypdf' package.") from exc

    reader = PdfReader(BytesIO(file_bytes))
    chunks: list[str] = []
    total = 0
    for page in reader.pages:
        text = page.extract_text() or ""
        if not text.strip():
            continue
        remaining = max_chars - total
        if remaining <= 0:
            break
        chunks.append(text[:remaining])
        total += len(chunks[-1])
    return "\n\n".join(chunks)

