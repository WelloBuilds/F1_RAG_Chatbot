from __future__ import annotations
import os
from pathlib import Path

_driver = None

def load_config():
    config = {
        "URI": os.getenv("NEO4J_URI", "").strip(),
        "USERNAME": os.getenv("NEO4J_USERNAME", "").strip(),
        "PASSWORD": os.getenv("NEO4J_PASSWORD", "").strip(),
        "DATABASE": os.getenv("NEO4J_DATABASE", "").strip(),
    }
    path = Path(__file__).parent / "config.txt"
    if path.exists():
        with path.open(encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip().upper()
                if not config.get(key):
                    config[key] = value.strip()
    return config

def _get_driver():
    global _driver
    if _driver is None:
        cfg = load_config()
        if not cfg.get("URI") or not cfg.get("USERNAME") or not cfg.get("PASSWORD"):
            raise ValueError("Set NEO4J_URI, NEO4J_USERNAME and NEO4J_PASSWORD.")
        from neo4j import GraphDatabase
        _driver = GraphDatabase.driver(cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"]))
        _driver.verify_connectivity()
    return _driver

def execute_query(query, parameters=None):
    cfg = load_config()
    kwargs = {"database": cfg["DATABASE"]} if cfg.get("DATABASE") else {}
    with _get_driver().session(**kwargs) as session:
        result = session.run(query, parameters or {})
        return [record.data() for record in result]

def close_connection():
    global _driver
    if _driver is not None:
        _driver.close()
        _driver = None
