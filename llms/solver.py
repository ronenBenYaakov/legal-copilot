from huggingface_hub import InferenceClient
from pathlib import Path

from config import (
    HF_API_TOKEN,
    SOLVER_MODEL,
    MAX_SOLVER_TOKENS,
    LLM_TEMPERATURE,
)

_PROMPT_PATH = Path("prompts/solver.txt")

def _load_instructions() -> str:
    if not _PROMPT_PATH.exists():
        raise FileNotFoundError(f"Missing prompt file: {_PROMPT_PATH}")
    return _PROMPT_PATH.read_text(encoding="utf-8").strip()

_client = InferenceClient(model=SOLVER_MODEL, token=HF_API_TOKEN)
_SOLVER_INSTRUCTIONS = _load_instructions()

def solve_with_context(context_block: str) -> str:
    user_msg = (
        "<CONTEXT>\n"
        + context_block
        + "\n</CONTEXT>\n\n"
        + "Write the answer using the required headings only."
    )

    resp = _client.chat.completions.create(
        messages=[
            {"role": "system", "content": _SOLVER_INSTRUCTIONS},
            {"role": "user", "content": user_msg},
        ],
        max_tokens=MAX_SOLVER_TOKENS,
        temperature=LLM_TEMPERATURE,
    )

    return resp.choices[0].message.content.strip()
