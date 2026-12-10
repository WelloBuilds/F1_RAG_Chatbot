"""Build the unchanged Milestone 2 graph against a remote Neo4j/Aura database.

This reuses Create_kg.py's schema and batching helpers; it only changes where the
CSV folder and credentials come from so it works cleanly on Kaggle.
"""
from __future__ import annotations
import os
from pathlib import Path
from neo4j import GraphDatabase

try:
    from . import Create_kg as kg
except ImportError:
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import Create_kg as kg


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing environment variable: {name}")
    return value


def main():
    folder = Path(require_env("F1_DATA"))
    missing = [name for name in kg.CSV_FILES if not (folder / name).is_file()]
    if missing:
        raise FileNotFoundError(f"F1_DATA={folder} is missing: {missing}")

    uri = require_env("NEO4J_URI")
    username = require_env("NEO4J_USERNAME")
    password = require_env("NEO4J_PASSWORD")
    database = os.getenv("NEO4J_DATABASE", "").strip() or None

    entity_rows, known_ids = kg.prepare_entities(folder)
    fact_rows, fact_rels, orphans = kg.prepare_facts(folder, known_ids)
    race_rels, race_orphans = kg.prepare_race_relationships(folder, known_ids)

    if race_orphans or any(orphans.values()):
        print("WARNING: source contains orphan references; inspect before submission.")

    driver = GraphDatabase.driver(uri, auth=(username, password))
    try:
        driver.verify_connectivity()
        kwargs = {"database": database} if database else {}
        with driver.session(**kwargs) as session:
            kg.create_constraints(session)

            for label, _, id_prop, _ in kg.ENTITIES:
                kg.run_in_batches(session, kg.node_statement(label, id_prop), entity_rows[label])

            for rel, (parent, rows) in race_rels.items():
                kg.run_in_batches(session, kg.relationship_statement("Race", rel, parent), rows)

            for label, _, id_prop, _ in kg.FACTS:
                kg.run_in_batches(session, kg.node_statement(label, id_prop), fact_rows[label])
                for rel, parent, _ in kg.FACT_RELATIONSHIPS[label]:
                    kg.run_in_batches(
                        session,
                        kg.relationship_statement(label, rel, parent),
                        fact_rels[label][rel],
                    )

            nodes = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            rels = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    finally:
        driver.close()

    print(f"Neo4j graph: {nodes} nodes, {rels} relationships")
    print("Expected Milestone 2 totals: 51113 nodes, 163510 relationships")
    if (nodes, rels) != (51113, 163510):
        raise RuntimeError("Graph totals do not match the Milestone 2 target.")
    print("OK: remote graph matches Milestone 2 totals.")


if __name__ == "__main__":
    main()
