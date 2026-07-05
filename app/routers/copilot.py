"""GenAI copilot endpoints."""

from fastapi import APIRouter, Depends
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import schemas
from app.database import get_db
from app.models import Document, DocumentChunk
from app.services import copilot

router = APIRouter(tags=["copilot"])


@router.post("/copilot/ask", response_model=schemas.CopilotAnswer)
def ask(body: schemas.CopilotAsk, db: Session = Depends(get_db)):
    return copilot.ask(db, body.question)


@router.get("/copilot/documents")
def list_documents(db: Session = Depends(get_db)) -> list[dict]:
    """What's in the knowledge base (title, source, chunk count)."""
    rows = db.execute(
        select(Document, func.count(DocumentChunk.id))
        .outerjoin(DocumentChunk)
        .group_by(Document.id)
        .order_by(Document.title)
    ).all()
    return [
        {"id": doc.id, "title": doc.title, "source_name": doc.source_name,
         "source_url": doc.source_url, "language": doc.language,
         "published_year": doc.published_year, "chunks": chunk_count}
        for doc, chunk_count in rows
    ]
