from huggingface_hub import InferenceClient
from pathlib import Path

from config import (
    HF_API_TOKEN,
    QUERY_EXPANDER_MODEL,
    MAX_QUERY_EXPAND_TOKENS,
    LLM_TEMPERATURE,
)

_PROMPT_PATH = Path("prompts/query_expander.txt")

def _load_instructions() -> str:
    if not _PROMPT_PATH.exists():
        raise FileNotFoundError(f"Missing prompt file: {_PROMPT_PATH}")
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()

_client = InferenceClient(model=QUERY_EXPANDER_MODEL, token=HF_API_TOKEN)
_INSTRUCTIONS = _load_instructions()

def expand_query(user_situation: str) -> str:
    messages = [
        {"role": "system", "content": _INSTRUCTIONS},
        {"role": "user", "content": user_situation.strip()},
    ]

    resp = _client.chat.completions.create(
        messages=messages,
        max_tokens=MAX_QUERY_EXPAND_TOKENS,
        temperature=LLM_TEMPERATURE,
    )

    return resp.choices[0].message.content.strip()
