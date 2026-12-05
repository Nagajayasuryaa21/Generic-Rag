from openai import OpenAI

from rag.config import CHAT_MODEL

client = OpenAI()


def generate_answer(question: str, retrieved_chunks: list[str]) -> str:
    context = "\n\n---\n\n".join(retrieved_chunks)
    messages = [
        {
            "role": "system",
            "content": (
                "Answer the user's question using ONLY the context below. "
                "If the context doesn't contain the answer, say you don't know — "
                "do not make anything up.\n\nContext:\n" + context
            ),
        },
        {"role": "user", "content": question},
    ]
    response = client.chat.completions.create(model=CHAT_MODEL, messages=messages)
    return response.choices[0].message.content
