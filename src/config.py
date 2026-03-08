from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


@dataclass
class SearchResult:
    text: str
    source: str
    score: float


SUPPORTED_SUFFIXES = {".txt", ".csv", ".pdf", ".docx", ".xlsx"}


def ensure_dir(path: str | Path) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
