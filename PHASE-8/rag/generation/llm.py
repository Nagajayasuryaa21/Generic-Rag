"""
Answer generation — same job as generate_answer() in Phase 1. Not worth an
abstract base class yet: there's only one call site (the retrieval pipeline)
and one provider (OpenAI chat completions), so a plain function is enough.
Don't build the interface until a second provider actually shows up.
"""

from openai import OpenAI

from rag.config import CHAT_MODEL

client = OpenAI()


def generate_answer(question: str, retrieved_chunks: list[str]) -> str:
    """
    You already got this right in Phase 1 — port it over as-is: join
    retrieved_chunks into a context string, build a system message that
    instructs the model to answer only from that context (and say "I don't
    know" otherwise), plus a user message with the question, then call
    client.chat.completions.create(model=CHAT_MODEL, messages=...) and return
    response.choices[0].message.content.
    """
    # raise NotImplementedError
    
    
    context = "\n\n----\n\n".join(retrieved_chunks)
    message = [
        {
            "role":"system",
            "content":"Answer Only if that is available in the context, If the context doesn't contain the answer, say you don't know —, Do not answer if thet is not available in the context. The context :"+context
        },
        {
            "role":"user",
            "content":question
        }
    ]
    
    result = client.chat.completions.create(model=CHAT_MODEL,messages=message)
    return result.choices[0].message.content
