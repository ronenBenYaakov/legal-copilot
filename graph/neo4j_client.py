from neo4j import GraphDatabase
from neo4j.exceptions import ServiceUnavailable

from config import NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD

driver = None

def connect():
    global driver
    if not NEO4J_URI or not NEO4J_PASSWORD:
        return None

    try:
        driver = GraphDatabase.driver(
            NEO4J_URI,
            auth=(NEO4J_USER, NEO4J_PASSWORD),
        )
        with driver.session() as s:
            s.run("RETURN 1").single()
        return driver
    except Exception:
        driver = None
        return None

def ensure_schema():
    if driver is None:
        return

    stmts = [
        "CREATE CONSTRAINT source_url_unique IF NOT EXISTS FOR (s:Source) REQUIRE s.url IS UNIQUE",
        "CREATE CONSTRAINT entity_key_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.key IS UNIQUE",
        "CREATE INDEX entity_type_idx IF NOT EXISTS FOR (e:Entity) ON (e.entity_type)",
        "CREATE INDEX entity_name_idx IF NOT EXISTS FOR (e:Entity) ON (e.name)",
    ]

    with driver.session() as session:
        for cy in stmts:
            session.run(cy)
