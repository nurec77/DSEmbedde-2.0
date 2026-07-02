from __future__ import annotations

import json
from io import BytesIO
from typing import Dict, List

import pandas as pd

from .pdf_utils import extract_pdf_text
from .codebook_parser import _decode_text_bytes


def parse_additional_metadata_bytes(file_bytes: bytes, filename: str) -> Dict[str, str]:
    """
    Return lightweight metadata hints. This parser is intentionally conservative:
    it extracts a global description and optional per-variable notes if possible.
    """
    lname = filename.lower()
    if lname.endswith(".txt"):
        text = _decode_text_bytes(file_bytes)
        return {"global_text": text[:5000]}
    if lname.endswith(".pdf"):
        text = extract_pdf_text(file_bytes, max_chars=10000)
        return {"global_text": text[:10000]}
    if lname.endswith(".json"):
        payload = json.loads(file_bytes.decode("utf-8", errors="replace"))
        if isinstance(payload, dict):
            return {"global_text": json.dumps(payload, ensure_ascii=False)[:5000]}
        return {"global_text": str(payload)[:5000]}
    if lname.endswith(".csv"):
        df = pd.read_csv(BytesIO(file_bytes))
        return {"global_text": f"metadata_table_rows={len(df)}; cols={','.join(map(str, df.columns))}"}
    if lname.endswith(".xlsx"):
        df = pd.read_excel(BytesIO(file_bytes))
        return {"global_text": f"metadata_sheet_rows={len(df)}; cols={','.join(map(str, df.columns))}"}
    return {"global_text": ""}


def merge_additional_metadata_texts(metadata_maps: List[Dict[str, str]]) -> str:
    chunks = [m.get("global_text", "").strip() for m in metadata_maps if m.get("global_text", "").strip()]
    return "\n\n".join(chunks)
