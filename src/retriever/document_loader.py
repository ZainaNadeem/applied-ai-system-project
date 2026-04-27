import re
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    text: str
    source: str
    chunk_id: int


def load_documents(data_dir: str | Path, chunk_size: int = 300) -> list[Chunk]:
    data_dir = Path(data_dir)
    chunks: list[Chunk] = []
    chunk_id = 0
    for path in sorted(data_dir.glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
        for para in paragraphs:
            words = para.split()
            for i in range(0, len(words), chunk_size):
                chunk_text = " ".join(words[i : i + chunk_size])
                if chunk_text:
                    chunks.append(Chunk(text=chunk_text, source=path.name, chunk_id=chunk_id))
                    chunk_id += 1
    return chunks
