import sys
import anthropic
from retrieval import hybrid_search
from anthropic.types import MessageParam

client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
MODEL = "claude-haiku-5-5"      # cheap and fast; confirm current model names in Anthropic's docs

SYSTEM = """You answer questions about a lecture document using ONLY the sources provided.

Rules:
- Use only information in the sources. Do not use outside knowledge.
- After each claim, cite the page it came from, like [p. 7] or [pp. 8-9].
- If the sources do not contain the answer, reply exactly: "I couldn't find this in the document." and nothing else.
- Be concise."""

def format_context(rows):
    parts = []
    for _id, p1, p2, text in rows:
        pages = f"p. {p1}" if p1 == p2 else f"pp. {p1}-{p2}"
        parts.append(f"[Source: {pages}]\n{text}")
    return "\n\n---\n\n".join(parts)

def answer(question, k=5):
    sources = hybrid_search(question, k)
    context = format_context(sources)
    messages: list[MessageParam] = [{
        "role": "user",
        "content": f"Sources:\n\n{context}\n\nQuestion: {question}",
    }]
    msg = client.messages.create(
        model=MODEL,
        max_tokens=600,
        system=SYSTEM,
        messages=messages,
    )
    reply = "".join(b.text for b in msg.content if b.type == "text")
    return reply, sources

if __name__ == "__main__":
    reply, sources = answer(sys.argv[1])
    print(reply)
    print("\nRetrieved:", [(s[0], s[1], s[2]) for s in sources])