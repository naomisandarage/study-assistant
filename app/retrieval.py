
import os
import re
import sys
import psycopg2
from pgvector.psycopg2 import register_vector
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("all-MiniLM-L6-v2")
DSN = os.environ.get("DATABASE_URL", "dbname=study user=study password=study host=127.0.0.1 port=5433")

def get_conn():
    conn = psycopg2.connect(DSN)
    register_vector(conn)
    return conn

def vector_search(question, k=5):
    """Nearest chunks by cosine distance (<=> is pgvector's cosine distance operator)."""
    q_emb = model.encode(question)
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT id, page_start, page_end, text
               FROM chunks
               ORDER BY embedding <=> %s
               LIMIT %s""",
            (q_emb, k),
        )
        return cur.fetchall()

def keyword_search(question, k=5):
    """Full-text search. Words are OR'd together so a long natural-language
    question still matches chunks containing some of its words."""
    words = re.findall(r"\w+", question.lower())
    if not words:
        return []
    tsquery = " | ".join(words)
    with get_conn() as conn, conn.cursor() as cur:
        cur.execute(
            """SELECT id, page_start, page_end, text
               FROM chunks, to_tsquery('english', %s) AS q
               WHERE tsv @@ q
               ORDER BY ts_rank(tsv, q) DESC
               LIMIT %s""",
            (tsquery, k),
        )
        return cur.fetchall()

def hybrid_search(question, k=5, pool=20, rrf_k=60):
    """Reciprocal rank fusion: each chunk scores 1/(rrf_k + rank) in every
    list it appears in; scores are summed and chunks re-sorted."""
    scores, rows = {}, {}
    for results in (vector_search(question, pool), keyword_search(question, pool)):
        for rank, row in enumerate(results, start=1):
            scores[row[0]] = scores.get(row[0], 0) + 1 / (rrf_k + rank)
            rows[row[0]] = row
    best = sorted(scores, key=scores.get, reverse=True)[:k]
    return [rows[i] for i in best]

if __name__ == "__main__":
    q = sys.argv[1]
    for name, fn in [("VECTOR", vector_search), ("KEYWORD", keyword_search), ("HYBRID", hybrid_search)]:
        print(f"\n=== {name} ===")
        for id_, p1, p2, text in fn(q, 5):
            print(f"[chunk {id_}, pp. {p1}-{p2}] {text[:120]}...")