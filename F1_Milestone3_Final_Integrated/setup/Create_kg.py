#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Create_kg.py - builds the Formula 1 Knowledge Graph in Neo4j (CSEN903, Milestone 2).

What it does
  1. reads the connection settings from config.txt BY KEY (URI, USERNAME, PASSWORD, optional DATABASE);
  2. reads nine CSV files that sit in the same directory as this script;
  3. creates uniqueness constraints, then the parent (entity) nodes, then the Race nodes,
     then the fact nodes (Result, Qualifying, PitStop) and every relationship of the schema;
  4. checks the node / relationship totals against what the CSV files imply.

Properties of the build
  * Idempotent: every node and relationship is written with MERGE on its unique identifier,
    so running the script again never creates duplicates.
  * Missing values (the literal \\N, and empty cells such as q2 / q3) are NOT stored: the
    property is simply left out of the node.
  * Types follow the schema: identifiers and whole numbers -> integers, points / lat / lng /
    fastestLapSpeed -> floats, Driver.dob and Race.date -> Neo4j dates, everything else
    (including times such as q1, fastestLapTime, duration) -> strings.
  * The Result file is loaded as it is. Shared drives (the same driver with two Result rows in
    one race) are therefore kept; the queries are the place that deals with them.
"""

import csv
import datetime
import sys
import time
from pathlib import Path

from neo4j import GraphDatabase
from neo4j.exceptions import Neo4jError

BATCH_SIZE = 1000          # rows sent to Neo4j per transaction
MISSING_TOKEN = "\\N"      # the literal two characters \N used by the CSV files


# ---------------------------------------------------------------------------------------------
# 1. Small helpers: locating files, reading config.txt, converting CSV text to typed values
# ---------------------------------------------------------------------------------------------
def candidate_folders():
    """The CSV files and config.txt are expected next to this script (fall back to the current directory)."""
    return [Path(__file__).resolve().parent, Path.cwd()]


def locate_directory(required_files):
    for folder in candidate_folders():
        if all((folder / name).is_file() for name in required_files):
            return folder
    first = candidate_folders()[0]
    missing = [n for n in required_files if not (first / n).is_file()]
    raise FileNotFoundError(f"Could not find {missing} in {first} (or in the current directory).")


def locate_config():
    for folder in candidate_folders():
        if (folder / "config.txt").is_file():
            return folder / "config.txt"
    raise FileNotFoundError(f"Could not find config.txt in {candidate_folders()[0]} (or in the current directory).")


def load_config(path):
    """Read KEY=VALUE lines. Values are looked up by key, never by line number."""
    values = {}
    with open(path, encoding="utf-8-sig") as handle:
        for line in handle:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)       # split on the FIRST '=' only: passwords may contain '='
            values[key.strip().upper()] = value.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if not values.get(key):
            raise ValueError(f"config.txt has no value for {key}")
    return values


def clean(text):
    """CSV text -> stripped string, or None when the value is missing (\\N or empty)."""
    if text is None:
        return None
    text = text.strip()
    if text == "" or text == MISSING_TOKEN:
        return None
    return text


def as_str(text):
    return clean(text)


def as_int(text):
    text = clean(text)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        number = float(text)                       # tolerate "12.0"; refuse real fractions
        if not number.is_integer():
            raise ValueError(f"expected a whole number, got {text!r}")
        return int(number)


def as_float(text):
    text = clean(text)
    return None if text is None else float(text)


def as_date(text):
    text = clean(text)
    return None if text is None else datetime.date.fromisoformat(text)


def read_csv(path):
    with open(path, newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def build_props(row, fields):
    """Typed property map; missing values are omitted instead of being stored as null / '\\N'."""
    props = {}
    for prop_name, column, convert in fields:
        value = convert(row.get(column))
        if value is not None:
            props[prop_name] = value
    return props


# ---------------------------------------------------------------------------------------------
# 2. The schema, written down once: (property in the KG, column in the CSV, converter)
# ---------------------------------------------------------------------------------------------
ENTITIES = [   # order matters: parents are created before everything that points at them
    ("Season", "seasons.csv", "year", [
        ("year", "year", as_int)]),
    ("Status", "status.csv", "statusId", [
        ("statusId", "statusId", as_int), ("status", "status", as_str)]),
    ("Circuit", "circuits.csv", "circuitId", [
        ("circuitId", "circuitId", as_int), ("circuitRef", "circuitRef", as_str), ("circuit_name", "name", as_str),
        ("circuit_loc", "location", as_str), ("circuit_country", "country", as_str),
        ("lat", "lat", as_float), ("lng", "lng", as_float), ("alt", "alt", as_int)]),
    ("Constructor", "constructors.csv", "constructorId", [
        ("constructorId", "constructorId", as_int), ("constructorRef", "constructorRef", as_str),
        ("constructor_name", "name", as_str), ("constructor_nationality", "nationality", as_str)]),
    ("Driver", "drivers.csv", "driverId", [
        ("driverId", "driverId", as_int), ("driverRef", "driverRef", as_str), ("number", "number", as_int),
        ("code", "code", as_str), ("forename", "forename", as_str), ("surname", "surname", as_str),
        ("dob", "dob", as_date), ("nationality", "nationality", as_str)]),
    ("Race", "races.csv", "raceId", [
        ("raceId", "raceId", as_int), ("year", "year", as_int), ("round", "round", as_int),
        ("name", "name", as_str), ("date", "date", as_date), ("time", "time", as_str)]),
]

FACTS = [      # (label, file, id property, fields, extra identifiers needed for the relationships)
    ("Result", "results.csv", "resultId", [
        ("resultId", "resultId", as_int), ("number", "number", as_int), ("grid", "grid", as_int),
        ("position", "position", as_int), ("positionText", "positionText", as_str),
        ("positionOrder", "positionOrder", as_int), ("points", "points", as_float), ("laps", "laps", as_int),
        ("time", "time", as_str), ("milliseconds", "milliseconds", as_int), ("fastestLap", "fastestLap", as_int),
        ("rank", "rank", as_int), ("fastestLapTime", "fastestLapTime", as_str),
        ("fastestLapSpeed", "fastestLapSpeed", as_float)]),
    ("Qualifying", "qualifying.csv", "qualifyId", [
        ("qualifyId", "qualifyId", as_int), ("number", "number", as_int), ("position", "position", as_int),
        ("q1", "q1", as_str), ("q2", "q2", as_str), ("q3", "q3", as_str)]),
    ("PitStop", "pit_stops.csv", "eventId", [
        ("eventId", None, None), ("stop", "stop", as_int), ("lap", "lap", as_int), ("time", "time", as_str),
        ("duration", "duration", as_str), ("milliseconds", "milliseconds", as_int)]),
]

# (child label, relationship type, parent label, foreign-key column in the child's CSV)
FACT_RELATIONSHIPS = {
    "Result": [("FOR_RACE", "Race", "raceId"), ("BY_DRIVER", "Driver", "driverId"),
               ("FOR_CONSTRUCTOR", "Constructor", "constructorId"), ("HAS_STATUS", "Status", "statusId")],
    "Qualifying": [("FOR_RACE", "Race", "raceId"), ("BY_DRIVER", "Driver", "driverId"),
                   ("FOR_CONSTRUCTOR", "Constructor", "constructorId")],
    "PitStop": [("FOR_RACE", "Race", "raceId"), ("BY_DRIVER", "Driver", "driverId")],
}
ID_PROPERTY = {label: id_prop for label, _, id_prop, _ in ENTITIES}
ID_PROPERTY.update({label: id_prop for label, _, id_prop, *_ in FACTS})

CSV_FILES = [file for _, file, *_ in ENTITIES] + [file for _, file, *_ in FACTS]


# ---------------------------------------------------------------------------------------------
# 3. Cypher: only two statement shapes are used (MERGE a node / MERGE a relationship)
# ---------------------------------------------------------------------------------------------
def node_statement(label, id_prop):
    # MERGE on the unique identifier = no duplicate nodes on a re-run; SET n = props rewrites the properties
    return f"UNWIND $rows AS row MERGE (n:{label} {{{id_prop}: row.id}}) SET n = row.props"


def relationship_statement(child, rel_type, parent):
    return (f"UNWIND $rows AS row "
            f"MATCH (a:{child} {{{ID_PROPERTY[child]}: row.a}}) "
            f"MATCH (b:{parent} {{{ID_PROPERTY[parent]}: row.b}}) "
            f"MERGE (a)-[:{rel_type}]->(b)")


def write_batch(session, query, rows):
    def work(tx):
        tx.run(query, rows=rows).consume()
    execute = getattr(session, "execute_write", None) or session.write_transaction   # driver 5.x / 4.x
    execute(work)


def run_in_batches(session, query, rows):
    for start in range(0, len(rows), BATCH_SIZE):
        write_batch(session, query, rows[start:start + BATCH_SIZE])


def create_constraints(session):
    """One uniqueness constraint per label (also gives the index that makes MERGE fast)."""
    for label, id_prop in ID_PROPERTY.items():
        name = f"kg_{label.lower()}_{id_prop.lower()}"
        modern = f"CREATE CONSTRAINT {name} IF NOT EXISTS FOR (n:{label}) REQUIRE n.{id_prop} IS UNIQUE"
        legacy = f"CREATE CONSTRAINT {name} IF NOT EXISTS ON (n:{label}) ASSERT n.{id_prop} IS UNIQUE"
        try:
            session.run(modern).consume()
        except Neo4jError:
            try:
                session.run(legacy).consume()          # Neo4j 4.0 - 4.3 syntax
            except Neo4jError as error:
                print(f"  warning: could not create the constraint on {label}.{id_prop}: {error.message}")


# ---------------------------------------------------------------------------------------------
# 4. Building the payloads from the CSV files
# ---------------------------------------------------------------------------------------------
def prepare_entities(folder):
    payload, known_ids = {}, {}
    for label, file, id_prop, fields in ENTITIES:
        rows = []
        for raw in read_csv(folder / file):
            props = build_props(raw, fields)
            if id_prop not in props:
                raise ValueError(f"{file}: a row has no {id_prop}: {raw}")
            rows.append({"id": props[id_prop], "props": props})
        payload[label] = rows
        known_ids[label] = {row["id"] for row in rows}
    return payload, known_ids


def prepare_facts(folder, known_ids):
    nodes, relationships, orphans = {}, {}, {}
    for label, file, id_prop, fields in FACTS:
        node_rows = []
        rel_rows = {rel: [] for rel, _, _ in FACT_RELATIONSHIPS[label]}
        for raw in read_csv(folder / file):
            if label == "PitStop":     # eventId is built as raceId:driverId:stop
                event_id = f"{as_int(raw['raceId'])}:{as_int(raw['driverId'])}:{as_int(raw['stop'])}"
                props = build_props(raw, [f for f in fields if f[1] is not None])
                props["eventId"] = event_id
                key = event_id
            else:
                props = build_props(raw, fields)
                key = props[id_prop]
            node_rows.append({"id": key, "props": props})
            for rel, parent, column in FACT_RELATIONSHIPS[label]:
                parent_id = as_int(raw.get(column))
                if parent_id is None or parent_id not in known_ids[parent]:
                    orphans.setdefault((label, rel), []).append(key)      # would be silently skipped by MATCH
                else:
                    rel_rows[rel].append({"a": key, "b": parent_id})
        nodes[label] = node_rows
        relationships[label] = rel_rows
    return nodes, relationships, orphans


def prepare_race_relationships(folder, known_ids):
    relationships, orphans = {"AT_CIRCUIT": ("Circuit", []), "IN_SEASON": ("Season", [])}, []
    for raw in read_csv(folder / "races.csv"):
        race_id = as_int(raw["raceId"])
        for rel, parent, column in (("AT_CIRCUIT", "Circuit", "circuitId"), ("IN_SEASON", "Season", "year")):
            parent_id = as_int(raw.get(column))
            if parent_id is None or parent_id not in known_ids[parent]:
                orphans.append((rel, race_id))
            else:
                relationships[rel][1].append({"a": race_id, "b": parent_id})
    return relationships, orphans


# ---------------------------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------------------------
def main():
    started = time.time()
    folder = locate_directory(CSV_FILES)
    config = load_config(locate_config())
    session_args = {"database": config["DATABASE"]} if config.get("DATABASE") else {}   # never hardcode a database name

    print(f"Reading CSV files from {folder}")
    entity_rows, known_ids = prepare_entities(folder)
    fact_rows, fact_rels, orphans = prepare_facts(folder, known_ids)
    race_rels, race_orphans = prepare_race_relationships(folder, known_ids)
    if race_orphans:
        print(f"  warning: {len(race_orphans)} Race rows point to a missing Circuit/Season (first: {race_orphans[:3]})")
    for (label, rel), keys in orphans.items():
        print(f"  warning: {len(keys)} {label} rows point to a missing parent for :{rel} (first: {keys[:3]})")

    driver = GraphDatabase.driver(config["URI"], auth=(config["USERNAME"], config["PASSWORD"]))
    try:
        driver.verify_connectivity()
        with driver.session(**session_args) as session:
            print("Creating uniqueness constraints ...")
            create_constraints(session)

            for label, _, id_prop, _ in ENTITIES:       # parents first (Race is last because it needs Circuit and Season)
                rows = entity_rows[label]
                run_in_batches(session, node_statement(label, id_prop), rows)
                print(f"  {label:<12} {len(rows):>7} nodes")

            for rel, (parent, rows) in race_rels.items():
                run_in_batches(session, relationship_statement("Race", rel, parent), rows)
                print(f"  Race -[:{rel}]-> {parent:<10} {len(rows):>7} relationships")

            for label, _, id_prop, _ in FACTS:          # fact nodes only after every parent exists
                rows = fact_rows[label]
                run_in_batches(session, node_statement(label, id_prop), rows)
                print(f"  {label:<12} {len(rows):>7} nodes")
                for rel, parent, _ in FACT_RELATIONSHIPS[label]:
                    rel_rows = fact_rels[label][rel]
                    run_in_batches(session, relationship_statement(label, rel, parent), rel_rows)
                    print(f"  {label} -[:{rel}]-> {parent:<12} {len(rel_rows):>7} relationships")

            nodes_in_db = session.run("MATCH (n) RETURN count(n) AS c").single()["c"]
            rels_in_db = session.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
    finally:
        driver.close()

    expected_nodes = sum(len({r["id"] for r in rows}) for rows in list(entity_rows.values()) + list(fact_rows.values()))
    expected_rels = (sum(len(rows) for _, rows in race_rels.values())
                     + sum(len(rows) for rels in fact_rels.values() for rows in rels.values()))
    print(f"Graph now holds {nodes_in_db} nodes and {rels_in_db} relationships "
          f"(the CSV files imply {expected_nodes} and {expected_rels}).")
    if (nodes_in_db, rels_in_db) != (expected_nodes, expected_rels):
        print("  note: the totals differ - this is expected only if the database already contained other data.")
    print(f"Done in {time.time() - started:.1f} s")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:      # readable message instead of a long traceback for the common problems
        print(f"ERROR: {error}", file=sys.stderr)
        sys.exit(1)
