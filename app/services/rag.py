"""RAG foundation: document ingestion, chunking, and retrieval.

RAG = Retrieval-Augmented Generation. Instead of hoping the LLM
memorized Morocco's water plan, we store trusted documents, find the
paragraphs relevant to the user's question, and hand exactly those to
the model — so answers are grounded and citable.

Retrieval here uses PostgreSQL full-text search (the indexed `tsv`
column): zero extra infrastructure, zero API keys, works offline.
The `embedding vector(1024)` column already exists as the upgrade
path to semantic search once an embedding provider is configured.

Document format (data/documents/*.md):

    ---
    title: ...
    source_name: ...
    source_url: ...
    published_year: 2024
    language: en
    ---
    body text...
"""

from pathlib import Path

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.models import Document, DocumentChunk

CHUNK_MAX_CHARS = 900
CHUNK_OVERLAP_CHARS = 150


def chunk_text(body: str, max_chars: int = CHUNK_MAX_CHARS,
               overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Split text into ~max_chars pieces, preferring paragraph breaks.

    Chunks overlap slightly so a sentence sitting on a boundary is
    fully present in at least one chunk.
    """
    paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
    chunks: list[str] = []
    current = ""
    for paragraph in paragraphs:
        if current and len(current) + len(paragraph) + 2 > max_chars:
            chunks.append(current)
            current = current[-overlap:] if overlap else ""
        current = f"{current}\n\n{paragraph}".strip()
    if current:
        chunks.append(current)
    return chunks


def _parse_front_matter(raw: str) -> tuple[dict, str]:
    if not raw.startswith("---"):
        return {}, raw
    _, front, body = raw.split("---", 2)
    metadata = {}
    for line in front.strip().splitlines():
        if ":" in line:
            key, value = line.split(":", 1)
            metadata[key.strip()] = value.strip()
    return metadata, body.strip()


def ingest_documents(db: Session, folder: Path) -> int:
    """Load every .md file in `folder`; re-ingesting replaces chunks."""
    count = 0
    for path in sorted(folder.glob("*.md")):
        metadata, body = _parse_front_matter(path.read_text(encoding="utf-8"))
        title = metadata.get("title", path.stem)

        document = db.scalar(select(Document).where(Document.title == title))
        if document is None:
            document = Document(title=title)
            db.add(document)
        document.source_name = metadata.get("source_name", "unknown")
        document.source_url = metadata.get("source_url")
        document.published_year = int(metadata["published_year"]) if metadata.get("published_year") else None
        document.language = metadata.get("language", "fr")
        document.chunks.clear()  # cascade deletes old chunks on re-ingest
        # Flush the deletes now: within a single flush SQLAlchemy emits
        # INSERTs before DELETEs, so re-ingesting would collide on the
        # (document_id, chunk_index) unique constraint.
        db.flush()
        for index, content in enumerate(chunk_text(body)):
            document.chunks.append(DocumentChunk(chunk_index=index, content=content))
        count += 1
    db.commit()
    return count


def search_chunks(db: Session, query: str, k: int = 5) -> list[dict]:
    """Top-k chunks by full-text rank.

    websearch_to_tsquery parses free-form text safely (handles quotes,
    ignores syntax injection). ts_rank scores how well a chunk's tsv
    matches. 'simple' config = language-neutral tokens, matching how
    the tsv column is built in db/schema.sql.
    """
    rows = db.execute(text("""
        SELECT d.title, d.source_name, c.content,
               ts_rank(c.tsv, websearch_to_tsquery('simple', :query)) AS rank
        FROM document_chunks c
        JOIN documents d ON d.id = c.document_id
        WHERE c.tsv @@ websearch_to_tsquery('simple', :query)
        ORDER BY rank DESC
        LIMIT :k
    """), {"query": query, "k": k}).all()
    return [
        {"title": title, "source_name": source, "content": content, "rank": float(rank)}
        for title, source, content, rank in rows
    ]
