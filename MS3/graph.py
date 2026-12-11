
from neo4j import GraphDatabase
from pathlib import Path

def load_config():
    config = {}
    path = Path(__file__).parent / "config.txt"

    with open(path) as file:
        for line in file:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue

            key, value = line.split("=", 1)
            config[key.strip().upper()] = value.strip()

    return config


config = load_config()

driver = GraphDatabase.driver(
    config["URI"],
    auth=(config["USERNAME"], config["PASSWORD"])
)


def execute_query(query, parameters=None):
    with driver.session() as session:
        result = session.run(query, parameters or {})
        return [record.data() for record in result]


def close_connection():
    driver.close()
