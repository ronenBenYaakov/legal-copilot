from typing import List, Dict, Any

from embeddings.embeddings import embed_query, embed_documents
from utils.cosine import cosine_sim
from config import COMMUNITY_MIN_SCORE

def score_communities(
    expanded_query: str,
    communities: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    if not communities:
        return []

    q_vec = embed_query(expanded_query)
    summaries = [c["summary"] for c in communities]
    sum_vecs = embed_documents(summaries)

    scored = []
    for c, v in zip(communities, sum_vecs):
        scored.append({**c, "score": cosine_sim(q_vec, v)})

    return sorted(scored, key=lambda x: x["score"], reverse=True)
