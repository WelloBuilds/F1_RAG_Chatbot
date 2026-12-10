"""Run the 30 required QA scenarios through the *integrated* assistant.

This replaces the older qa_runner.py that called Member 1 only. It exercises:
Member 1 NLU -> Member 4 cache/clarification -> Member 2 retrieval -> Member 3 LLM.
Results are saved as JSONL for report/error-analysis evidence.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from adapters.member1_bridge import Member1NLUBridge
from adapters.member2_bridge import Member2RetrievalBridge
from adapters.member3_bridge import Member3LLMBridge
from adapters.neo4j_graph_client import Neo4jGraphClient
from integration.controller import process_chat_turn
from integration.session_state import SessionContext

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "qa_end_to_end.jsonl"

QA_CASES = [
    ("QA01", ["How many points did Lewis Hamilton score in the 2021 season?"]),
    ("QA02", ["What are Sebastian Vettel's career statistics?"]),
    ("QA03", ["Show Fernando Alonso's points and wins year by year from 2010 to 2015."]),
    ("QA04", ["How many wins and podiums does Lewis Hamilton have at Silverstone?"]),
    ("QA05", ["How many points did Mercedes score in the 2021 season?"]),
    ("QA06", ["Show Red Bull's constructor performance from 2018 through 2021."]),
    ("QA07", ["How reliable was Williams between 2014 and 2021?"]),
    ("QA08", ["Who finished ahead more often, Lando Norris or Daniel Ricciardo at McLaren?"]),
    ("QA09", ["Compare Lewis Hamilton and Valtteri Bottas as Mercedes teammates in 2021."]),
    ("QA10", ["Compare Fernando Alonso and Felipe Massa at Ferrari from 2010 to 2013."]),
    ("QA11", ["Who won the 2021 British Grand Prix?"]),
    ("QA12", ["What was Lewis Hamilton's finishing result at the 2021 British Grand Prix?"]),
    ("QA13", ["Which circuit hosted the 2021 British Grand Prix, and where is it located?"]),
    ("QA14", ["Who took pole at the 2021 British Grand Prix?"]),
    ("QA15", ["How many Q3 appearances did Charles Leclerc have in 2022?"]),
    ("QA16", ["How many pit stops did Lewis Hamilton make at the 2021 British Grand Prix?"]),
    ("QA17", ["What was the fastest pit stop at the 2022 Dutch Grand Prix?"]),
    ("QA18", ["Did Lewis Hamilton switch teams between the 2012 and 2013 seasons?"]),
    ("QA19", ["Which drivers changed teams between 2020 and 2021?"]),
    ("QA20", ["Which drivers competed in the 2022 season?"]),
    ("QA21", ["How many career wins did Schumacher have?"]),
    ("QA22", ["What were Rosberg's career statistics?"]),
    ("QA23", ["How many podiums did Villeneuve score in his career?"]),
    ("QA24", ["How many points did Lewis Hamilton score in 2021?", "And in 2020?"]),
    ("QA25", ["How many points did Mercedes score in 2020?", "And in 2021?"]),
    ("QA26", ["What was Lewis Hamilton's result at the 2021 British Grand Prix?", "And at the 2021 Monaco Grand Prix?"]),
    ("QA27", ["Who won the 2022 FIFA World Cup?"]),
    ("QA28", ["What is the weather in Cairo today?"]),
    ("QA29", ["How many points did Lewis Hamilton score in the 1950 season?"]),
    ("QA30", ["How reliable was Williams between 1950 and 1955?"]),
]


def slim(result):
    out = {k: v for k, v in result.items() if k not in {"retrieval"}}
    r = result.get("retrieval")
    if r:
        out["retrieval"] = {
            "template": r.template, "parameters": r.parameters, "rows": r.rows,
            "cypher": r.cypher, "answerable": r.answerable,
        }
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-a", default="groq/qwen-27b")
    parser.add_argument("--model-b", default="groq/gpt-oss-120b")
    parser.add_argument("--out", default=str(OUT))
    args = parser.parse_args()

    nlu = Member1NLUBridge()
    graph = Neo4jGraphClient()
    retrieval = Member2RetrievalBridge(graph)
    llm = Member3LLMBridge(ROOT / "models.json", ROOT / "logs" / "qa_runner_turns.jsonl", ROOT / ".env")
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    records = []

    for case_id, turns in QA_CASES:
        ctx = SessionContext()
        for turn_no, text in enumerate(turns, 1):
            result = process_chat_turn(
                user_message=text, context=ctx, model_a=args.model_a, model_b=args.model_b,
                nlu=nlu, retrieval_service=retrieval, llm=llm, style="few_shot",
            )
            record = {
                "case_id": case_id, "turn": turn_no, "question": text,
                "result": slim(result), "cache_after": ctx.cache_snapshot(),
            }
            records.append(record)
            print(case_id, turn_no, result.get("type"), result.get("intent", ctx.intent))

    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    api_fallbacks = 0
    for rec in records:
        result = rec.get("result", {})
        for key in ("ui_message_a", "ui_message_b"):
            api_fallbacks += int(result.get(key) == "API connection error")
    print(f"Saved {len(records)} turns from {len(QA_CASES)} cases to {path}")
    print(f"API fallbacks observed: {api_fallbacks}")
    if api_fallbacks:
        print("NOTE: fallback behavior is valid, but rerun after provider quota resets for cleaner final evidence.")


if __name__ == "__main__":
    main()
