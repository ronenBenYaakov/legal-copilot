import numpy as np
from config import HF_EMBED_CLIENT

def flatten_embedding(embedding):
    if hasattr(embedding, "tolist"):
        return embedding.tolist()
    if isinstance(embedding, list) and len(embedding) == 1 and hasattr(embedding[0], "item"):
        return [embedding[0].item()]
    return [float(x) for x in embedding]

async def embed_text(text):
    embedding = HF_EMBED_CLIENT.feature_extraction(
        text,
        model="BAAI/bge-large-en-v1.5"
    )
    if isinstance(embedding[0], list) or hasattr(embedding[0], "tolist"):
        return flatten_embedding(embedding[0])
    return flatten_embedding(embedding)

def cosine_similarity(a, b):
    a, b = np.array(a), np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10)
