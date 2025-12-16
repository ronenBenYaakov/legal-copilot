from huggingface_hub import InferenceClient
from typing import List

from config import HF_API_TOKEN, EMBEDDING_MODEL

_client = InferenceClient(
    model=EMBEDDING_MODEL,
    token=HF_API_TOKEN,
)

def embed_query(text: str) -> List[float]:
    return _client.feature_extraction(text)

def embed_documents(texts: List[str]) -> List[List[float]]:
    return [_client.feature_extraction(t) for t in texts]
