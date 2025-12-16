from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import graph.neo4j_client as neo4j_client
from pydantic import ValidationError

from config import HF_API_TOKEN, SOLVER_MODEL, LLM_TEMPERATURE
from llms.solver import _client as solver_client  # reuse the same HF client
from schemas.kg import KGExtraction

# You already created this file and pasted instructions into it
_KG_PROMPT_PATH = Path("prompts/kg_extractor.txt")


def _load_kg_instructions() -> str:
    if not _KG_PROMPT_PATH.exists():
        raise FileNotFoundError(f"Missing KG prompt file: {_KG_PROMPT_PATH}")
    return _KG_PROMPT_PATH.read_text(encoding="utf-8").strip()


_KG_INSTRUCTIONS = _load_kg_instructions()


def _pack_search_results(search_results: List[Dict[str, Any]], max_items: int = 5) -> str:
    lines: List[str] = []
    for i, r in enumerate(search_results[:max_items], 1):
        title = (r.get("title") or "").strip()
        url = (r.get("url") or "").strip()
        snip = (r.get("snippet") or "").strip()
        lines.append(f"[{i}] TITLE: {title}\nURL: {url}\nSNIPPET: {snip}\n")
    return "\n".join(lines).strip()


def _extract_json(raw: str) -> Optional[dict]:
    # strict first
    try:
        return json.loads(raw)
    except Exception:
        pass

    # salvage first {...} block
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        return json.loads(raw[start : end + 1])
    except Exception:
        return None


def _split_key(k: str) -> Tuple[str, str]:
    # "Type:Name" -> ("Type", "Name"); fallback to ("Unknown", k)
    if ":" in k:
        t, name = k.split(":", 1)
        return t.strip() or "Unknown", name.strip() or k
    return "Unknown", k


def _normalize_rel_type(rt: str) -> str:
    # keep it simple + consistent for Neo4j property usage
    rt = re.sub(r"[^A-Za-z0-9_]+", "_", rt.strip())
    return rt.upper() if rt else "RELATED_TO"


def _coerce_dict_kg_to_lists(data: dict) -> dict:
    """
    Accepts either:
      A) list-style already (entities: [...], relations: [...]) -> returns unchanged
      B) dict-style (entities: {key: {...}}, relations: {src: {rel: tgt or [tgt...]}}) -> converts
    Returns a dict matching KGExtraction shape: {"entities":[...], "relations":[...]}
    """
    if not isinstance(data, dict):
        return data

    entities = data.get("entities")
    relations = data.get("relations")

    # If already list-style, leave it alone
    if isinstance(entities, list) and isinstance(relations, list):
        return data

    out_entities = []
    out_relations = []

    # ---- entities: dict -> list ----
    if isinstance(entities, dict):
        for key, meta in entities.items():
            etype, name = _split_key(key)
            aliases = []
            # optional metadata support if it exists
            if isinstance(meta, dict):
                aliases = meta.get("aliases") or meta.get("alias") or []
                if isinstance(aliases, str):
                    aliases = [aliases]
                if not isinstance(aliases, list):
                    aliases = []
            out_entities.append(
                {
                    "key": key,
                    "name": name,
                    "entity_type": etype,
                    "aliases": aliases,
                }
            )

    # ---- relations: dict -> list ----
    # Expected dict-style from your raw output:
    # relations = { "A": { "relType": "B", "relType2": ["C","D"] }, ... }
    if isinstance(relations, dict):
        for src_key, rel_block in relations.items():
            if not isinstance(rel_block, dict):
                continue
            for rel_type, tgt in rel_block.items():
                # tgt can be a string or list of strings
                if isinstance(tgt, list):
                    targets = [x for x in tgt if isinstance(x, str) and x.strip()]
                elif isinstance(tgt, str) and tgt.strip():
                    targets = [tgt]
                else:
                    targets = []

                for tgt_key in targets:
                    out_relations.append(
                        {
                            "source_key": src_key,
                            "target_key": tgt_key,
                            "rel_type": _normalize_rel_type(rel_type),
                            "modality": "extracted",
                            "confidence": 0.6,
                            "evidence": "",
                        }
                    )

    # ensure both fields exist as lists
    return {
        "entities": out_entities,
        "relations": out_relations,
    }


def extract_kg_from_search(
    search_results: List[Dict[str, Any]],
    debug: bool = False,
) -> Optional[KGExtraction]:
    if not search_results:
        return KGExtraction(entities=[], relations=[])

    evidence_pack = _pack_search_results(search_results, max_items=5)

    # We keep the instructions in the system message, and snippets as user content.
    messages = [
        {"role": "system", "content": _KG_INSTRUCTIONS},
        {
            "role": "user",
            "content": "<SEARCH_SNIPPETS>\n"
            + evidence_pack
            + "\n</SEARCH_SNIPPETS>\n\nReturn ONLY valid JSON.",
        },
    ]

    resp = solver_client.chat.completions.create(
        messages=messages,
        max_tokens=1200,
        temperature=LLM_TEMPERATURE,
    )

    raw = resp.choices[0].message.content or ""
    if debug:
        print("=== KG EXTRACTOR RAW (head) ===")
        print(raw[:600])

    data = _extract_json(raw)
    if data is None:
        if debug:
            print("KG extractor: could not parse JSON.")
        return None

    data = _coerce_dict_kg_to_lists(data)

    try:
        return KGExtraction.model_validate(data)
    except ValidationError as e:
        if debug:
            print("KG extractor: validation error:", e)
        return None


# helper function to ingest into Neo4j:
def _community_id_for_query(expanded_query: str) -> str:
    return hashlib.sha1(expanded_query.strip().encode("utf-8")).hexdigest()[:16]


def _make_community_summary(expanded_query: str, search_results: List[Dict[str, Any]]) -> str:
    # Keep it simple: summarize the snippets into a “community summary”.
    evidence_pack = _pack_search_results(search_results, max_items=5)

    messages = [
        {"role": "system", "content": "You summarize evidence into a compact knowledge-graph community summary."},
        {
            "role": "user",
            "content": (
                "Summarize the key legal facts/rules/entities from these snippets.\n"
                "Return plain text only.\n\n"
                f"QUERY:\n{expanded_query}\n\n"
                f"SNIPPETS:\n{evidence_pack}\n"
            ),
        },
    ]

    resp = solver_client.chat.completions.create(
        messages=messages,
        max_tokens=350,
        temperature=0.0,
    )
    return (resp.choices[0].message.content or "").strip()


def ingest_search_results_to_neo4j(
    expanded_query: str,
    search_results: List[Dict[str, Any]],
    debug: bool = False,
) -> None:
    if neo4j_client.driver is None:
        if debug:
            print("Neo4j not available; skipping ingest.")
        return

    if not search_results:
        if debug:
            print("No search results; skipping ingest.")
        return

    extraction = extract_kg_from_search(search_results, debug=debug)
    if extraction is None:
        if debug:
            print("Extractor returned None; skipping ingest.")
        return

    community_id = _community_id_for_query(expanded_query)
    community_summary = _make_community_summary(expanded_query, search_results)

    retrieved_at = datetime.now(timezone.utc).isoformat()

    with neo4j_client.driver.session() as session:
        # 1) Upsert sources
        for r in search_results:
            session.run(
                """
                MERGE (s:Source {url:$url})
                SET s.title = $title,
                    s.snippet = $snippet,
                    s.retrieved_at = $retrieved_at,
                    s.last_query = $expanded_query
                """,
                url=r.get("url", ""),
                title=r.get("title", ""),
                snippet=r.get("snippet", ""),
                retrieved_at=retrieved_at,
                expanded_query=expanded_query,
            )

        # 2) Upsert entities + mentions
        for e in extraction.entities:
            session.run(
                """
                MERGE (n:Entity {key:$key})
                SET n.name = $name,
                    n.entity_type = $entity_type,
                    n.aliases = $aliases
                """,
                key=e.key,
                name=e.name,
                entity_type=e.entity_type,
                aliases=e.aliases,
            )

            # Attach mentions: each source mentions each extracted entity
            for r in search_results:
                session.run(
                    """
                    MATCH (s:Source {url:$url})
                    MATCH (n:Entity {key:$key})
                    MERGE (s)-[:MENTIONS]->(n)
                    """,
                    url=r.get("url", ""),
                    key=e.key,
                )

        # 3) Upsert relations between entities with provenance
        source_hint = search_results[0].get("url", "")
        for rel in extraction.relations:
            session.run(
                """
                MATCH (a:Entity {key:$source_key})
                MATCH (b:Entity {key:$target_key})
                MERGE (a)-[r:REL {rel_type:$rel_type, source_hint:$source_hint}]->(b)
                SET r.modality = $modality,
                    r.confidence = $confidence,
                    r.evidence = $evidence,
                    r.last_seen = $retrieved_at,
                    r.query = $expanded_query
                """,
                source_key=rel.source_key,
                target_key=rel.target_key,
                rel_type=rel.rel_type,
                source_hint=source_hint,
                modality=rel.modality,
                confidence=rel.confidence,
                evidence=rel.evidence,
                retrieved_at=retrieved_at,
                expanded_query=expanded_query,
            )

        # 4) Upsert a Community node for this query + connect it to what we just ingested
        session.run(
            """
            MERGE (c:Community {id:$community_id})
            SET  c.summary = $summary,
                 c.last_query = $expanded_query,
                 c.updated_at = $retrieved_at
            """,
            community_id=community_id,
            summary=community_summary,
            expanded_query=expanded_query,
            retrieved_at=retrieved_at,
        )

        # connect community -> sources from this query
        session.run(
            """
            MATCH (c:Community {id:$community_id})
            MATCH (s:Source)
            WHERE s.last_query = $expanded_query
            MERGE (c)-[:HAS_SOURCE]->(s)
            """,
            community_id=community_id,
            expanded_query=expanded_query,
        )

        # connect community -> entities mentioned by those sources
        session.run(
            """
            MATCH (c:Community {id:$community_id})
            MATCH (s:Source)
            WHERE s.last_query = $expanded_query
            MATCH (s)-[:MENTIONS]->(e:Entity)
            MERGE (c)-[:HAS_ENTITY]->(e)
            """,
            community_id=community_id,
            expanded_query=expanded_query,
        )

    if debug:
        print(
            f"Ingested: {len(search_results)} sources, "
            f"{len(extraction.entities)} entities, "
            f"{len(extraction.relations)} relations ✅"
        )
