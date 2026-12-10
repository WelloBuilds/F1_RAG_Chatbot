
import json
from integration.logging_service import log_model_turn

def test_log_contains_required_fields(tmp_path):
    path = tmp_path / "log.jsonl"
    log_model_turn(
        path=path,
        user_message="q",
        intent="intent",
        entities={"driver":"x"},
        template="template",
        cypher="MATCH ...",
        parameters={"x":1},
        retrieved_results=[{"A":1}],
        prompt="prompt",
        answer="answer",
        model="model",
        latency_seconds=0.1,
        input_tokens=10,
        output_tokens=5,
    )
    row = json.loads(path.read_text().strip())
    for key in (
        "user_message","intent","entities","template","cypher",
        "retrieved_results","prompt","answer","model",
        "latency_seconds","input_tokens","output_tokens",
    ):
        assert key in row
