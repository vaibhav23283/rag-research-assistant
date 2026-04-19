from groq import Groq
from dotenv import load_dotenv
import os

load_dotenv()
client = Groq(api_key=os.getenv('GROQ_API_KEY'))

MODEL = "llama-3.3-70b-versatile"


def build_prompt(query: str, context_chunks: list) -> str:
    """Build a RAG prompt with retrieved context and citation instructions."""
    context_parts = []

    for i, chunk in enumerate(context_chunks, 1):
        context_parts.append(
            f"[Source {i}: {chunk['source']}, Page {chunk['page_num']}]\n"
            f"{chunk['chunk_text']}"
        )

    context = "\n\n---\n\n".join(context_parts)

    return f"""You are a research assistant. Answer the question using ONLY
the provided document excerpts. If the answer is not in the excerpts,
say 'I could not find this in the uploaded documents.'

For each fact you mention, cite the source like: [Source 1] or [Source 2].

DOCUMENT EXCERPTS:
{context}

QUESTION: {query}

ANSWER (with citations):"""


def generate_answer(query: str, context_chunks: list) -> str:
    """Send prompt to Groq LLM and return the answer."""
    prompt = build_prompt(query, context_chunks)

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
        max_tokens=1024
    )

    return response.choices[0].message.content