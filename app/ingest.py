import re
import sys
import fitz
from retrieval import model, get_conn

CHUNK_WORDS = 200
OVERLAP_WORDS = 40

def extract_pages(path):
    """Return a list of (page_number, text), with 1-based page numbers."""
    doc = fitz.open(path)
    pages = []
    for i, page in enumerate(doc):
        text = re.sub(r"(?:\.\s*){4,}", " ", page.get_text())  # collapse dot leaders
        pages.append((i + 1, text))
    doc.close()
    return pages

def chunk_pages(pages):
    words = []  # (word, page_number)
    for page_num, text in pages:
        for w in text.split():
            words.append((w, page_num))

    chunks = []
    step = CHUNK_WORDS - OVERLAP_WORDS
    for start in range(0, len(words), step):
        window = words[start:start + CHUNK_WORDS]
        if len(window) < 30:
            break
        chunks.append({
            "text": " ".join(w for w, _ in window),
            "page_start": window[0][1],
            "page_end": window[-1][1],
        })
    return chunks

def ingest(path, title, filename=None):
    pages = extract_pages(path)
    chunks = chunk_pages(pages)
    embeddings = model.encode([c["text"] for c in chunks])

    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO documents (title, filename) VALUES (%s, %s) RETURNING id",
            (title, filename or path),
        )
        doc_id = cur.fetchone()[0]
        for i, (c, emb) in enumerate(zip(chunks, embeddings)):
            cur.execute(
                """INSERT INTO chunks
                   (document_id, chunk_index, page_start, page_end, text, embedding)
                   VALUES (%s, %s, %s, %s, %s, %s)""",
                (doc_id, i, c["page_start"], c["page_end"], c["text"], emb),
            )
    return doc_id, len(chunks)

if __name__ == "__main__":
    doc_id, n = ingest(sys.argv[1], sys.argv[2])
    print(f"Ingested document id={doc_id} ({n} chunks)")