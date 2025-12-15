import uuid
from config import splitter, SIMILARITY_THRESHOLD
from embeddings import embed_text, cosine_similarity

async def embed_and_save(text, source, collection):
    chunks = splitter.split_text(text)
    for i, chunk in enumerate(chunks):
        vector = await embed_text(chunk)
        collection.add(
            ids=[str(uuid.uuid4())],
            documents=[chunk],
            metadatas=[{"source": source, "chunk_index": i}],
            embeddings=[vector]
        )

async def search_chroma(query, collection):
    query_vector = await embed_text(query)
    results = collection.get(include=["documents", "embeddings", "metadatas"])

    candidates = []
    for doc, emb, meta in zip(results["documents"], results["embeddings"], results["metadatas"]):
        sim = cosine_similarity(query_vector, emb)
        if sim >= SIMILARITY_THRESHOLD:
            candidates.append({"text": doc, "similarity": sim, "meta": meta})

    if not candidates:
        return ""

    candidates.sort(key=lambda x: x["similarity"], reverse=True)
    return candidates[0]["text"]
