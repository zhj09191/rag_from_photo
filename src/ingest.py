from __future__ import annotations

from pathlib import Path

import pandas as pd
from docx import Document
from pypdf import PdfReader

from .config import SUPPORTED_SUFFIXES


def _read_txt(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def _read_csv(path: Path) -> str:
    df = pd.read_csv(path)
    return "\n".join(df.astype(str).fillna("").agg(" | ".join, axis=1).tolist())


def _read_xlsx(path: Path) -> str:
    sheets = pd.read_excel(path, sheet_name=None)
    lines: list[str] = []
    for sheet_name, df in sheets.items():
        lines.append(f"[Sheet] {sheet_name}")
        lines.extend(df.astype(str).fillna("").agg(" | ".join, axis=1).tolist())
    return "\n".join(lines)


def _read_pdf(path: Path) -> str:
    reader = PdfReader(str(path))
    return "\n".join((page.extract_text() or "") for page in reader.pages)


def _read_docx(path: Path) -> str:
    doc = Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def read_file(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return _read_txt(path)
    if suffix == ".csv":
        return _read_csv(path)
    if suffix == ".xlsx":
        return _read_xlsx(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    raise ValueError(f"Unsupported file type: {path}")


def load_corpus(data_dir: str | Path) -> list[tuple[str, str]]:
    data_path = Path(data_dir)
    items: list[tuple[str, str]] = []
    for fp in sorted(data_path.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        text = read_file(fp).strip()
        if text:
            items.append((str(fp), text))
    return items
