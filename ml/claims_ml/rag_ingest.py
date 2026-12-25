"""Turn the CMS manual PDFs into searchable passages in ml.rag_chunk.

Pipeline: PDF -> clean lines (with page number) -> sections -> passages of ~220 words -> embeddings.
Splitting on the manual's own section numbers matters: the section is what a person would cite.

Usage: python -m claims_ml.rag_ingest [--dry-run]     (PDFs come from scripts/download_cms_manuals.sh)
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from claims_ml.db import connect
from claims_ml.ollama import EMBED_MODEL, embed

REPO = Path(__file__).resolve().parents[2]
MANUALS_DIR = REPO / "data" / "raw" / "cms_manuals"
MANUALS_LIST = Path(__file__).resolve().parents[1] / "eval" / "cms_manuals.tsv"

MAX_WORDS = 220
OVERLAP_WORDS = 40

HEADING = re.compile(r"^(\d{1,3}(?:\.\d{1,3})*)\.?\s*[-–—]\s*(\S.*)$")
REVISION = re.compile(r"^\(\s*Rev\b", re.IGNORECASE)


@dataclass(frozen=True)
class Manual:
    doc_id: str
    title: str
    url: str

    @property
    def path(self) -> Path:
        return MANUALS_DIR / f"{self.doc_id}.pdf"


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    doc_title: str
    url: str
    section: str
    section_title: str
    page: int
    text: str

    @property
    def embed_text(self) -> str:
        """Passage plus its heading: a paragraph alone often does not say what it is about."""
        return f"{self.section_title}\n{self.text}"


def load_manuals(path: Path = MANUALS_LIST) -> list[Manual]:
    rows = [line.split("\t") for line in path.read_text().splitlines() if line and not line.startswith("#")]
    return [Manual(*row) for row in rows]


def read_lines(path: Path) -> list[tuple[int, str]]:
    """(page, line) pairs, without blank lines and bare page numbers."""
    lines = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        for raw in (page.extract_text() or "").splitlines():
            line = re.sub(r"\s+", " ", raw).strip()
            if line and not line.isdigit():
                lines.append((page_no, line))
    return lines


def split_sections(lines: list[tuple[int, str]]) -> list[tuple[str, str, list[tuple[int, str]]]]:
    """(section, title, lines). A heading only counts when a '(Rev. ...)' line follows it within
    three lines, which is how the manuals mark real sections. The table of contents has no such line."""
    sections, i = [], 0
    while i < len(lines):
        m = HEADING.match(lines[i][1])
        rev = next((j for j in range(i + 1, min(i + 4, len(lines))) if REVISION.match(lines[j][1])), None)
        if m and rev is not None:
            wrapped_title = [text for _, text in lines[i + 1:rev]]
            sections.append((m.group(1), " ".join([m.group(2), *wrapped_title]), []))
            i = rev + 1
            continue
        if sections:
            sections[-1][2].append(lines[i])
        i += 1
    return sections


def chunk_section(lines: list[tuple[int, str]], max_words: int = MAX_WORDS,
                  overlap: int = OVERLAP_WORDS) -> list[tuple[int, str]]:
    """Fixed-size windows of words; the overlap keeps a rule that crosses a border whole in one of them."""
    words = [(page, w) for page, line in lines for w in line.split()]
    out, start = [], 0
    while start < len(words):
        window = words[start:start + max_words]
        out.append((window[0][0], " ".join(w for _, w in window)))
        if start + max_words >= len(words):
            break
        start += max_words - overlap
    return out


def build_chunks(manual: Manual, lines: list[tuple[int, str]]) -> list[Chunk]:
    chunks, seen = [], Counter()
    for section, title, body in split_sections(lines):
        for page, text in chunk_section(body):
            seen[section] += 1
            chunks.append(Chunk(f"{manual.doc_id}:{section}:{seen[section]}", manual.doc_id, manual.title,
                                manual.url, section, title, page, text))
    return chunks


def store(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    """Replaces the whole table in one transaction, so a search never sees half an index."""
    with connect() as conn, conn.cursor() as cur:
        cur.execute("DELETE FROM ml.rag_chunk")
        cur.executemany(
            "INSERT INTO ml.rag_chunk (chunk_id, doc_id, doc_title, url, section, section_title, page, text, "
            "embed_model, embedding) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
            [(c.chunk_id, c.doc_id, c.doc_title, c.url, c.section, c.section_title, c.page, c.text,
              EMBED_MODEL, str(v)) for c, v in zip(chunks, vectors, strict=True)],
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true", help="parse and count only: no embeddings, no database")
    args = ap.parse_args()

    chunks: list[Chunk] = []
    for manual in load_manuals():
        if not manual.path.exists():
            print(f"missing {manual.path}. Run scripts/download_cms_manuals.sh first.", file=sys.stderr)
            return 1
        found = build_chunks(manual, read_lines(manual.path))
        if not found:
            print(f"no sections recognised in {manual.path}", file=sys.stderr)
            return 1
        digest = hashlib.sha256(manual.path.read_bytes()).hexdigest()[:12]
        print(f"{manual.doc_id:<10} sha256 {digest}  {len({c.section for c in found}):>4} sections  "
              f"{len(found):>5} passages")
        chunks += found
    if args.dry_run:
        return 0
    vectors = embed([c.embed_text for c in chunks], kind="document")
    store(chunks, vectors)
    print(f"ml.rag_chunk: {len(chunks)} passages embedded with {EMBED_MODEL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
