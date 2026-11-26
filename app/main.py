import os
import shutil
import tempfile
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from answer import answer
from ingest import ingest
from retrieval import get_conn

app = FastAPI(title="Study RAG")
HERE = os.path.dirname(__file__)

class Question(BaseModel):
    question: str
    k: int = 5

@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))

@app.get("/documents")
def list_documents():
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT d.id, d.title, d.filename, count(c.id)
               FROM documents d LEFT JOIN chunks c ON c.document_id = d.id
               GROUP BY d.id ORDER BY d.id"""
        )
        return [{"id": r[0], "title": r[1], "filename": r[2], "chunks": r[3]}
                for r in cur.fetchall()]

@app.post("/documents")
def upload_document(title: str = Form(...), file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        shutil.copyfileobj(file.file, tmp)
    try:
        doc_id, n_chunks = ingest(tmp.name, title, filename=file.filename)
    finally:
        os.remove(tmp.name)
    return {"id": doc_id, "title": title, "chunks": n_chunks}

@app.post("/ask")
def ask(body: Question):
    q = body.question.strip()
    if not q:
        raise HTTPException(status_code=400, detail="Question is empty")
    reply, sources = answer(q, body.k)
    return {
        "answer": reply,
        "sources": [
            {"chunk_id": s[0], "page_start": s[1], "page_end": s[2], "snippet": s[3][:200]}
            for s in sources
        ],
    }