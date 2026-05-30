import os

from openai import OpenAI

SYSTEM_PROMPT = (
    "Answer ONLY from the provided context. "
    "If the context does not contain enough information, say you don't know."
)


def _get_client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY is not set. Add it to your .env file."
        )
    return OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )


def answer_with_context(
    context: str, question: str, model: str | None = None
) -> str:
    client = _get_client()
    model = model or os.environ.get("OPENROUTER_MODEL", "openai/gpt-4.1-mini")

    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Context:\n{context}\n\nQuestion:\n{question}",
            },
        ],
    )
    return completion.choices[0].message.content
