import graph.neo4j_client as neo4j_client
from graph.communities import score_communities
from search.serper import serper_search
from llms.query_expander import expand_query
from llms.solver import solve_with_context
from graph.ingestion import ingest_search_results_to_neo4j
from config import TOP_K_COMMUNITIES, COMMUNITY_MIN_SCORE, SERPER_TOP_K


# ---------------------------
# Neo4j setup
# ---------------------------
neo4j_client.connect()
neo4j_client.ensure_schema()

# ---------------------------
# Helpers
# ---------------------------

def fetch_communities(expanded_query: str, limit: int = TOP_K_COMMUNITIES):
    with neo4j_client.driver.session() as session:
        has_any = session.run("MATCH (c:Community) RETURN count(c) AS n").single()["n"]
    if has_any == 0:
        return []

    if neo4j_client.driver is None:
        return []

    with neo4j_client.driver.session() as session:
        rows = session.run(
            """
            MATCH (c:Community)
            WHERE c.summary IS NOT NULL
            RETURN c.id AS id, c.summary AS summary
            ORDER BY c.updated_at DESC
            LIMIT $limit
            """,
            limit=limit,
        ).data()

    return [{"community_id": r["id"], "summary": r["summary"]} for r in rows]


def build_context(expanded_query: str, debug: bool = False):
    communities = fetch_communities(expanded_query)
    scored = score_communities(expanded_query, communities)

    if not scored or scored[0]["score"] < COMMUNITY_MIN_SCORE:
        results = serper_search(expanded_query, SERPER_TOP_K)
        ingest_search_results_to_neo4j(expanded_query, results, debug=True)

        return {
            "expanded_query": expanded_query,
            "used_search": True,
            "top_score": scored[0]["score"] if scored else None,
            "communities": scored[:TOP_K_COMMUNITIES],
            "search_results": results,
        }

    return {
        "expanded_query": expanded_query,
        "used_search": False,
        "top_score": scored[0]["score"],
        "communities": scored[:TOP_K_COMMUNITIES],
        "search_results": [],
    }


def print_graph_counts(label: str):
    if neo4j_client.driver is None:
        print(f"[{label}] Neo4j not connected")
        return
    with neo4j_client.driver.session() as session:
        row = session.run(
            """
            MATCH (n)
            OPTIONAL MATCH (n)-[r]->()
            RETURN count(DISTINCT n) AS nodes, count(DISTINCT r) AS rels
            """
        ).single()
        print(f"[{label}] nodes={row['nodes']} rels={row['rels']}")


def run_debug(user_situation: str):
    print_graph_counts("BEFORE")
    print("\n==============================")
    print("USER INPUT")
    print("==============================")
    print(user_situation.strip())

    expanded = expand_query(user_situation)
    print("\n==============================")
    print("EXPANDED QUERY")
    print("==============================")
    print(expanded)

    ctx = build_context(expanded, debug=True)

    print("\n==============================")
    print("CONTEXT SUMMARY")
    print("==============================")
    print("Used web search:", ctx["used_search"])
    print("Top score:", ctx["top_score"])
    print("Communities:", len(ctx["communities"]))
    print("Search results:", len(ctx["search_results"]))

    context_block = (
        "Expanded query:\n"
        + ctx["expanded_query"]
        + "\n\nCOMMUNITIES:\n"
        + str(ctx["communities"])
        + "\n\nSEARCH RESULTS:\n"
        + str(ctx["search_results"])
    )

    print("\n==============================")
    print("SOLVER OUTPUT")
    print("==============================")
    print(solve_with_context(context_block))
    print_graph_counts("AFTER")


# ---------------------------
# Entry point
# ---------------------------

if __name__ == "__main__":
    user_input = """
    I was fired from my job in Maryland last week with no warning.
    My manager said it was “not a good fit,” but I had just complained to HR
    about unpaid overtime a few days earlier. I was a full-time hourly employee.
    Do I have any legal options?
    """

    run_debug(user_input)
