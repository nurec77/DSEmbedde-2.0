from __future__ import annotations

import json
import re
from io import BytesIO
from typing import List

import pandas as pd

from .schemas import CodebookEntry
from .pdf_utils import extract_pdf_text


def _decode_text_bytes(file_bytes: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin1"):
        try:
            return file_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return file_bytes.decode("utf-8", errors="replace")


def _normalize_header(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(text).lower()).strip("_")


def _normalize_variable_name(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(text).lower())


def _find_col_by_aliases(cols: dict[str, str], aliases: set[str]) -> str | None:
    for alias in aliases:
        if alias in cols:
            return cols[alias]
    return None


def _infer_variable_column(df: pd.DataFrame, dataset_columns: list[str] | None = None) -> str | None:
    if df.empty:
        return None
    normalized_dataset = {_normalize_variable_name(c) for c in (dataset_columns or [])}
    best_col = None
    best_score = 0
    for col in df.columns:
        values = df[col].dropna().astype(str).head(500)
        if values.empty:
            continue
        variable_like = values.str.fullmatch(r"[A-Za-z_][A-Za-z0-9_]{0,80}").mean()
        overlap = 0
        if normalized_dataset:
            overlap = sum(1 for value in values if _normalize_variable_name(value) in normalized_dataset)
        score = int(overlap * 10 + variable_like * 100)
        if score > best_score:
            best_col = col
            best_score = score
    if best_col is not None and best_score >= 30:
        return best_col
    return None


def _normalize_colmap(df: pd.DataFrame, dataset_columns: list[str] | None = None) -> dict:
    cols = {_normalize_header(c): c for c in df.columns}
    variable_aliases = {
        "variable_name",
        "variable",
        "var",
        "name",
        "column",
        "column_name",
        "field",
        "field_name",
        "item",
        "item_name",
        "variable_id",
        "var_name",
    }
    label_aliases = {
        "variable_label",
        "label",
        "variable_label_text",
        "question",
        "question_text",
        "frage",
        "fragetext",
        "title",
        "short_description",
    }
    description_aliases = {
        "description",
        "desc",
        "definition",
        "meaning",
        "explanation",
        "notes",
        "note",
        "comment",
        "comments",
        "long_description",
        "beschreibung",
        "erlaeuterung",
    }
    value_label_aliases = {
        "value_labels",
        "value_label",
        "values",
        "labels",
        "categories",
        "category",
        "answer_options",
        "answers",
        "options",
        "codes",
        "code_values",
        "response_options",
        "antwortoptionen",
        "auspraegungen",
    }
    return {
        "variable_name": _find_col_by_aliases(cols, variable_aliases) or _infer_variable_column(df, dataset_columns),
        "variable_label": _find_col_by_aliases(cols, label_aliases),
        "description": _find_col_by_aliases(cols, description_aliases),
        "value_labels": _find_col_by_aliases(cols, value_label_aliases),
    }


def _parse_df_to_entries(
    df: pd.DataFrame,
    source_file: str,
    dataset_columns: list[str] | None = None,
) -> List[CodebookEntry]:
    colmap = _normalize_colmap(df, dataset_columns)
    if not colmap["variable_name"]:
        return []
    out: List[CodebookEntry] = []
    for _, row in df.iterrows():
        name = str(row.get(colmap["variable_name"], "")).strip()
        if not name:
            continue
        out.append(
            CodebookEntry(
                variable_name=name,
                variable_label=_as_text_or_none(row.get(colmap["variable_label"])) if colmap["variable_label"] else None,
                description=_as_text_or_none(row.get(colmap["description"])) if colmap["description"] else None,
                value_labels=_as_text_or_none(row.get(colmap["value_labels"])) if colmap["value_labels"] else None,
                source_file=source_file,
            )
        )
    return out


def _as_text_or_none(value) -> str | None:
    if value is None:
        return None
    txt = str(value).strip()
    if not txt or txt.lower() == "nan":
        return None
    return txt


def parse_codebook_bytes(
    file_bytes: bytes,
    filename: str,
    dataset_columns: list[str] | None = None,
) -> List[CodebookEntry]:
    lname = filename.lower()
    if lname.endswith(".csv"):
        df = pd.read_csv(BytesIO(file_bytes))
        return _parse_df_to_entries(df, filename, dataset_columns)
    if lname.endswith(".xlsx"):
        workbook = pd.read_excel(BytesIO(file_bytes), sheet_name=None)
        out: List[CodebookEntry] = []
        for sheet_df in workbook.values():
            out.extend(_parse_df_to_entries(sheet_df, filename, dataset_columns))
        return out
    if lname.endswith(".json"):
        payload = json.loads(_decode_text_bytes(file_bytes))
        if isinstance(payload, list):
            df = pd.DataFrame(payload)
            return _parse_df_to_entries(df, filename, dataset_columns)
        if isinstance(payload, dict) and "variables" in payload and isinstance(payload["variables"], list):
            df = pd.DataFrame(payload["variables"])
            return _parse_df_to_entries(df, filename, dataset_columns)
        if isinstance(payload, dict):
            out: List[CodebookEntry] = []
            for k, v in payload.items():
                if isinstance(v, dict):
                    out.append(
                        CodebookEntry(
                            variable_name=str(k),
                            variable_label=_as_text_or_none(v.get("variable_label") or v.get("label")),
                            description=_as_text_or_none(v.get("description")),
                            value_labels=v.get("value_labels"),
                            source_file=filename,
                        )
                    )
            return out
        return []
    if lname.endswith(".txt"):
        text = _decode_text_bytes(file_bytes)
        return _parse_text_codebook(text, filename)
    if lname.endswith(".pdf"):
        text = extract_pdf_text(file_bytes, max_chars=20000)
        return _parse_text_codebook(text, filename)
    return []


def _parse_text_codebook(text: str, filename: str) -> List[CodebookEntry]:
    # Accept lightweight readme/codebook lines such as:
    # "var = description", "var: description", "- var: description",
    # "var; description", "var<TAB>description", plus indented continuation lines.
    out: List[CodebookEntry] = []
    current: CodebookEntry | None = None
    for line in text.splitlines():
        stripped = re.sub(r"^[\-\*\u2022]\s*", "", line.strip())
        if not stripped:
            current = None
            continue
        match = re.match(r"^([A-Za-z_][A-Za-z0-9_]{0,80})\s*(?:[:=]|\t|;)\s*(.+)$", stripped)
        if not match:
            if current and (line.startswith((" ", "\t")) or stripped.lower().startswith(("label", "values", "categories"))):
                extra = stripped.strip()
                if extra:
                    current.description = ((current.description or "") + " " + extra).strip()
            continue
        left, right = match.groups()
        name = left.strip()
        desc = right.strip()
        if current and name.lower() in {"label", "labels", "value", "values", "category", "categories", "antworten"}:
            current.description = ((current.description or "") + " " + stripped).strip()
            continue
        if name:
            current = CodebookEntry(variable_name=name, description=desc or None, source_file=filename)
            out.append(current)
    return out
