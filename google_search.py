import requests
from config import SERPER_API_KEY
from chroma_store import embed_and_save

async def search_google(query):
    headers = {"X-API-KEY": SERPER_API_KEY, "Content-Type": "application/json"}
    payload = {"q": query, "num": 1}

    resp = requests.post("https://google.serper.dev/search", json=payload, headers=headers)
    resp.raise_for_status()
    data = resp.json()

    snippet = ""
    organic = data.get("organic", [])
    if organic:
        snippet = organic[0].get("snippet", "")

    await embed_and_save(snippet, source=query)
    return snippet
