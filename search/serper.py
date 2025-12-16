import requests
from typing import List, Dict, Any

from config import SERPER_API_KEY, SERPER_ENDPOINT

def serper_search(query: str, k: int = 5) -> List[Dict[str, Any]]:
    if not SERPER_API_KEY:
        return []

    headers = {
        "X-API-KEY": SERPER_API_KEY,
        "Content-Type": "application/json",
    }
    payload = {"q": query, "num": k}

    try:
        r = requests.post(
            SERPER_ENDPOINT,
            headers=headers,
            json=payload,
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()

        results = []
        for item in (data.get("organic") or [])[:k]:
            results.append({
                "title": item.get("title", ""),
                "url": item.get("link", ""),
                "snippet": item.get("snippet", ""),
            })
        return results
    except Exception:
        return []
