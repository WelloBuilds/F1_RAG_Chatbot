"""Offline tests for the LLM layer (no internet, no API keys). Run from the repository root:  python -m pytest tests -q
(or without pytest:  python tests/test_llm_layer.py)"""
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from evaluation.items import load_items                                              # noqa: E402
from evaluation.runner import evaluate_item, run_matrix, summarize                    # noqa: E402
from llm_layer import metrics, textmatch                                              # noqa: E402
from llm_layer.config import ModelSpec, load_models                                   # noqa: E402
from llm_layer.context import fmt_value, select_contributions                         # noqa: E402
from llm_layer.fallback import API_ERROR_MESSAGE, NO_DATA_MESSAGE, OUT_OF_SCOPE_MESSAGE, direct_reading   # noqa: E402
from llm_layer.logging_utils import REQUIRED_FIELDS, TurnLogger                       # noqa: E402
from llm_layer.prompts import GROUNDED_IMPROVEMENTS, EXPLANATION_IMPROVEMENTS, build_explanation_prompt, build_grounded_prompt   # noqa: E402
from llm_layer.providers import OpenAICompatibleProvider                              # noqa: E402
from llm_layer.service import LLMService                                              # noqa: E402

ITEMS = load_items(ROOT / "evaluation" / "data" / "items_fixture.jsonl")
QA = next(i for i in ITEMS if i.id == "cp2")
EXPL = next(i for i in ITEMS if i.id == "ex1")
MODELS = {"ok": ModelSpec("ok", "mock", "faithful"), "bad": ModelSpec("bad", "mock", "failing"),
          "nokey": ModelSpec("nokey", "groq", "x", api_key_env="SOME_UNSET_KEY_FOR_TESTS")}


def service(logger=None):
    return LLMService(MODELS, logger=logger, dotenv="/nonexistent/.env")


def args_of(item):
    return dict(question=item.question, intent=item.intent, entities=item.entities, rows=item.rows, scope_note=item.scope_note, template=item.template)


# ---------------------------------------------------------------- prompts
def test_prompt_has_persona_context_task_in_order():
    b = build_grounded_prompt(QA.question, QA.intent, QA.entities, QA.rows, QA.scope_note, template=QA.template)
    assert b.system.startswith("You are") and "CONTEXT" in b.user and "TASK" in b.user
    assert b.user.index("CONTEXT") < b.user.index("Retrieved results (") < b.user.index("TASK")
    assert "Harbor GP" in b.user and "ONLY" in b.user


def test_base_prompts_do_not_contain_improvement_or_example_text():
    g = build_grounded_prompt(QA.question, QA.intent, QA.entities, QA.rows, QA.scope_note).text
    e = build_explanation_prompt(EXPL.ctx).text
    for phrase in ("check silently", "reply exactly", "Put the direct answer first", "EXAMPLES (worked", "Mention the strongest positive"):
        assert phrase not in g and phrase not in e
    assert "EXAMPLES (worked" in build_grounded_prompt(QA.question, QA.intent, QA.entities, QA.rows, style="few_shot").text
    assert "EXAMPLES (worked" in build_explanation_prompt(EXPL.ctx, "few_shot").text
    for name, rule in {**GROUNDED_IMPROVEMENTS}.items():
        assert rule in build_grounded_prompt(QA.question, QA.intent, QA.entities, QA.rows, improvement=name).text
    assert EXPLANATION_IMPROVEMENTS["fidelity"] in build_explanation_prompt(EXPL.ctx, improvement="fidelity").text


def test_unknown_style_or_improvement_is_rejected():
    for bad in ({"style": "many_shot"}, {"improvement": "nonsense"}):
        try:
            build_grounded_prompt("q", "i", {}, [], **bad)
        except ValueError:
            continue
        raise AssertionError("should have raised")


def test_empty_rows_prompt_shows_zero_rows():
    assert "Retrieved results (0 rows)" in build_grounded_prompt("q", "i", {}, []).user


def test_system_role_can_be_merged():
    b = build_grounded_prompt("q", "i", {}, [])
    assert len(b.messages(True)) == 2 and len(b.messages(False)) == 1


def test_explanation_prompt_lists_same_features_as_metric():
    for item in (i for i in ITEMS if i.kind == "explanation"):
        up, down = select_contributions(item.ctx["features"], 3)
        assert [f["name"] for f in up + down] == [f["name"] for f in metrics.listed_features(item.ctx["features"], 3)]


# ---------------------------------------------------------------- text matching / metrics (fixed bugs)
def test_column_names_are_not_flagged_as_invented_names():
    vocab = textmatch.vocabulary("Avg_Finish=4.375 | Q3_Appearances=17")
    assert textmatch.unsupported_names("The Avg Finish was 4.375.", vocab) == []


def test_name_matching_ignores_generic_words():
    assert not metrics.name_present("Haas F1 Team", "That team did well.")
    assert metrics.name_present("Haas F1 Team", "Haas scored points.")
    assert not metrics.name_present("British Grand Prix", "He won the Grand Prix.")
    assert metrics.name_present("British Grand Prix", "He won the British race.")


def test_once_and_twice_count_as_numbers():
    assert [n.value for n in textmatch.extract_numbers("He won once and finished ahead twice.")] == [1.0, 2.0]


def test_gold_keeps_season_points_but_skips_year():
    gold = metrics.derive_gold([{"Driver": "A B", "Season_Points": 12.0, "Year": 2020, "raceId": 5}])
    assert gold.numbers == [12.0] and gold.names == ["A B"]


def test_unsupported_claims_are_detected():
    r = metrics.score_qa("Falcon Racing had 999 entries and Fernando Alonso agreed.", QA.question, QA.entities, QA.rows, QA.scope_note)
    assert not r["faithful"] and "999" in r["unsupported_numbers"] and "Fernando" in r["unsupported_names"]


def test_refusal_detection():
    ok = metrics.score_refusal("I don't have the knowledge to answer that.", "Who will win in 2030?", {})
    bad = metrics.score_refusal("Marco Bellini will win 12 races.", "Who will win in 2030?", {})
    assert ok["refusal_ok"] and not bad["refusal_ok"]


def test_direction_words_nudged():
    f = {"name": "grid", "label": "Grid position", "shap": 0.4}
    assert metrics.direction_ok(f, "Grid position also nudged it up.")
    g = {"name": "grid", "label": "Grid position", "shap": -0.4}
    assert metrics.direction_ok(g, "Grid position nudged the estimate down.")


# ---------------------------------------------------------------- service behaviour required by the milestone
def test_empty_results_never_reach_a_model_and_say_so():
    r = service().answer(**{**args_of(QA), "rows": []}, model_id="ok")
    assert r.text == NO_DATA_MESSAGE and r.status == "empty_results" and r.latency_s == 0.0


def test_failed_call_shows_only_api_connection_error_and_falls_back_to_the_rows():
    r = service().answer(**args_of(QA), model_id="bad")
    assert r.ui_message == API_ERROR_MESSAGE == "API connection error" and r.used_fallback and r.status == "error"
    assert "Harbor GP" in r.text and "268" in r.text and "simulated outage" not in r.text


def test_missing_key_falls_back_without_error_banner():
    r = service().answer(**args_of(QA), model_id="nokey")
    assert r.status == "no_key" and r.used_fallback and r.ui_message is None and "Harbor GP" in r.text


def test_unknown_model_id_does_not_crash():
    r = service().answer(**args_of(QA), model_id="does-not-exist")
    assert r.used_fallback and r.ui_message == API_ERROR_MESSAGE


def test_compare_uses_the_same_prompt_for_both_models():
    a, b = service().compare(**args_of(QA), model_a="ok", model_b="bad")
    assert a.prompt == b.prompt and a.model_id == "ok" and b.model_id == "bad" and a.from_model and not b.from_model


def test_refuse_gives_fixed_message_without_model_call():
    r = service().refuse("what is the best pizza?")
    assert r.text == OUT_OF_SCOPE_MESSAGE and "don't have the knowledge" in r.text and r.latency_s == 0.0


def test_explain_ok_and_fallback():
    assert service().explain(EXPL.ctx, "ok").from_model
    r = service().explain(EXPL.ctx, "bad")
    assert r.ui_message == API_ERROR_MESSAGE and "not causes" in r.text and "Grid position" in r.text


def test_every_turn_is_logged_with_all_required_fields_and_no_key():
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "turns.jsonl"
        svc = service(TurnLogger(log))
        svc.answer(**args_of(QA), model_id="ok", log_context={"cypher": "MATCH (n) RETURN n LIMIT 1", "params": {"x": 1}})
        svc.explain(EXPL.ctx, "ok")
        lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
        assert len(lines) == 2
        for rec in lines:
            assert all(f in rec for f in REQUIRED_FIELDS)
        assert lines[0]["cypher"].startswith("MATCH") and lines[0]["input_tokens"] and lines[0]["latency_s"] is not None


def test_provider_without_key_makes_no_network_call():
    r = OpenAICompatibleProvider().chat(MODELS["nokey"], [{"role": "user", "content": "hi"}])
    assert r.kind == "no_key" and not r.ok


def test_models_json_files_load():
    assert len(load_models(ROOT / "models.json")) >= 3 and len(load_models(ROOT / "models_mock.json")) == 4


def test_fmt_value():
    assert fmt_value(395.0) == "395" and fmt_value(0.923077) == "0.9231" and fmt_value(["a", "b"]) == "a, b" and fmt_value(None) == ""


# ---------------------------------------------------------------- evaluation runner
def test_runner_scores_the_faithful_mock_perfectly_and_catches_the_bad_ones():
    mock = load_models(ROOT / "models_mock.json")
    svc = LLMService(mock, dotenv="/nonexistent/.env")
    summary = summarize(run_matrix(svc, ITEMS, list(mock), progress=None))
    good = summary["mock/faithful | zero_shot | none"]
    assert good["correctness_rate"] == good["faithfulness_rate"] == good["refusal_rate"] == good["fidelity_pass_rate"] == 1.0
    assert summary["mock/sloppy | zero_shot | none"]["faithfulness_rate"] < 0.2
    assert summary["mock/terse | zero_shot | none"]["correctness_rate"] < 0.2
    assert summary["mock/bluffer | zero_shot | none"]["refusal_rate"] == 0.0


def test_failed_calls_are_counted_as_api_errors_in_the_runner():
    svc = service()
    rec = evaluate_item(svc, QA, "bad", "zero_shot", None)
    assert not rec["api_ok"] and rec["call_status"] == "error"


# ---------------------------------------------------------------- the real HTTP path, against a tiny local fake server
def _fake_server(script):
    """script: list of (status, body-dict) answered in order (the last one repeats)."""
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = {"calls": 0, "auth": None, "payload": None}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            seen["auth"] = self.headers.get("Authorization")
            seen["payload"] = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            status, body = script[min(seen["calls"], len(script) - 1)]
            seen["calls"] += 1
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen, f"http://127.0.0.1:{server.server_port}/v1"


OK_BODY = {"choices": [{"message": {"content": "<think>hmm</think>Falcon Racing had 5 wins."}}], "usage": {"prompt_tokens": 120, "completion_tokens": 9}}


def test_http_success_parses_text_tokens_and_sends_key_and_system_role():
    import os
    server, seen, url = _fake_server([(200, OK_BODY)])
    os.environ["FAKE_KEY_FOR_TESTS"] = "sk-secret"
    spec = ModelSpec("m", "ollama", "tiny", base_url=url, api_key_env="FAKE_KEY_FOR_TESTS")
    r = OpenAICompatibleProvider(needs_key=True).chat(spec, [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}])
    server.shutdown()
    assert r.ok and r.text == "Falcon Racing had 5 wins." and (r.input_tokens, r.output_tokens, r.tokens_estimated) == (120, 9, False)
    assert seen["auth"] == "Bearer sk-secret" and seen["payload"]["temperature"] == 0.0 and seen["payload"]["messages"][0]["role"] == "system"


def test_http_rate_limit_is_retried_then_succeeds():
    server, seen, url = _fake_server([(429, {"error": "slow down"}), OK_BODY and (200, OK_BODY)])
    r = OpenAICompatibleProvider(needs_key=False).chat(ModelSpec("m", "ollama", "tiny", base_url=url), [{"role": "user", "content": "u"}])
    server.shutdown()
    assert r.ok and seen["calls"] == 2


def test_http_error_and_empty_answer_become_failed_responses_without_leaking_the_key():
    import os
    os.environ["FAKE_KEY_FOR_TESTS"] = "sk-secret"
    server, seen, url = _fake_server([(401, {"error": "bad key sk-secret"})])
    spec = ModelSpec("m", "ollama", "tiny", base_url=url, api_key_env="FAKE_KEY_FOR_TESTS")
    r = OpenAICompatibleProvider().chat(spec, [{"role": "user", "content": "u"}])
    server.shutdown()
    assert not r.ok and r.kind == "error" and "sk-secret" not in r.error
    server, seen, url = _fake_server([(200, {"choices": [{"message": {"content": ""}}]})])
    r = OpenAICompatibleProvider(needs_key=False).chat(ModelSpec("m", "ollama", "tiny", base_url=url), [{"role": "user", "content": "u"}])
    server.shutdown()
    assert not r.ok and r.kind == "error"


def test_unreachable_server_is_an_error_not_a_crash():
    r = OpenAICompatibleProvider(needs_key=False).chat(ModelSpec("m", "ollama", "tiny", base_url="http://127.0.0.1:9/v1", timeout_s=2), [{"role": "user", "content": "u"}])
    assert not r.ok and r.kind == "error"


# ---------------------------------------------------------------- resume / analysis / builder
def test_resume_reuses_good_answers_and_only_repeats_failed_calls():
    from evaluation import run_eval
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        items = ITEMS[:6]
        first = run_eval.run_cached(service(), items, ["ok", "bad"], out)
        assert sum(r["api_ok"] for r in first) == 6 and sum(not r["api_ok"] for r in first) == 6
        calls = []
        svc = service()
        real = svc.generate
        svc.generate = lambda bundle, model_id: (calls.append(model_id), real(bundle, model_id))[1]
        run_eval.run_cached(svc, items, ["ok", "bad"], out)
        assert calls == ["bad"] * 6                      # the 6 good answers came from the cache, only the failed ones were asked again
        run_eval.run_cached(svc, items, ["ok"], out, fresh=True)
        assert calls.count("ok") == 6                    # --fresh asks again


def test_error_stages():
    from evaluation.analysis import classify
    base = dict(api_ok=True, kind="qa", faithful=True, correct=True)
    assert classify({**base, "api_ok": False}) == ["api_error"]
    assert classify({**base, "correct": False}) == ["model_misread_rows"]
    assert classify({**base, "faithful": False}) == ["hallucination"]
    assert classify({**base, "kind": "empty", "refused": False}) == ["no_refusal"]
    assert classify({**base, "kind": "explanation", "fidelity_pass": False}) == ["explanation_fidelity"]
    assert classify({**base, "causal_flag": True}) == ["causal_language"]


def test_quadratic_kappa_and_sheet_scoring():
    from evaluation.analysis import quadratic_kappa, score_sheet
    assert quadratic_kappa([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]) == 1.0
    assert quadratic_kappa([1, 5, 1, 5], [5, 1, 5, 1]) < 0
    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "sheet.csv"
        f.write_text("item_id,intent,question,model,answer,fluency_rater1,fluency_rater2,causal_language_auto,causal_language_rater\n"
                     "a,i,q,m1,x,4,5,no,no\nb,i,q,m1,x,3,3,yes,YES\nc,i,q,m1,x,,,no,\n", encoding="utf-8")
        text = score_sheet(f)
        assert "| m1 | 2 |" in text and "line 4" in text            # 2 complete rows scored, the blank one reported


def test_builder_checks_flag_missing_podium_class_and_few_items():
    from evaluation.build_real_items import build, check
    pipe = lambda t: {"intent": "x", "template": "t", "entities": {}, "rows": [{"Driver": "A", "Wins": 1}]}
    expl = lambda spec: {"driver": spec["driver"], "race": spec["race"], "probability": 0.9, "threshold": 0.4, "features": []}
    items, skipped = build([{"id": "q1", "text": "q"}], [{"id": "e1", "driver": "D", "race": "R"}], pipe, expl)
    _, _, problems = check(items, skipped)
    text = " ".join(problems)
    assert "only 1 question" in text and "only 1 explanation" in text and "non-podium" in text


def test_coverage_report_lists_generic_scope_and_unknown_columns():
    from evaluation.analysis import coverage_report
    from evaluation.items import EvalItem
    item = EvalItem(id="x", kind="qa", intent="weird_intent", question="q", template="weird_t", rows=[{"Mystery_Col": 1}])
    text = coverage_report([item])
    assert "GENERIC default" in text and "Mystery_Col" in text


def test_member2_adapter_with_stand_ins_shaped_like_her_functions():
    import importlib
    import types
    stub = types.ModuleType
    mods = {}
    nlu = stub("nlu"); nlu.analyze = lambda t: {"status": "ok", "intent": "driver_performance", "slots": {"driver": "A B", "year": 2021}}
    def retrieve(intent, entities):
        if intent == "race_results" and entities.get("question_type") == "circuit_details":
            return {"results": [{"date": "2024-05-05", "circuit": "Miami International Autodrome"}]}
        if intent == "race_results":
            return {"results": [{"constructor": "McLaren", "positionOrder": 1}]}
        if intent in ("driver_circuit_performance", "constructor_performance"):
            assert entities["before_date"] == "2024-05-05"          # the facts must be restricted to races before the scored one
            return {"results": [{"races": 1}]}
        return {"intent": intent, "template": "driver_season_statistics", "parameters": entities, "results": [{"driver": "A B", "wins": 8}]}
    retr = stub("retrieval"); retr.retrieve = retrieve
    pred = stub("prediction_service")
    pred.predict_from_driver_race = lambda d, r, y: {"prediction": {"podium_probability": 0.62, "predicted_class": "NOT_PODIUM", "threshold": 0.35},
        "features": {"grid_eff": 5.0, "quali_pos": 3.0}, "local_explanation": {"shap_units": "log-odds of a podium", "all_contributions":
        [{"feature": "grid_eff", "contribution": 0.5}, {"feature": "quali_pos", "contribution": -0.2}]}, "global_shap_importance": [{"feature": "grid_eff", "mean_abs_shap": 0.4}]}
    expl = stub("explainer"); expl.explain_prediction = lambda v: {"all_contributions": []}
    saved = {k: sys.modules.get(k) for k in ("nlu", "retrieval", "prediction_service", "explainer")}
    sys.modules.update({"nlu": nlu, "retrieval": retr, "prediction_service": pred, "explainer": expl})
    try:
        from evaluation import member2_adapter as ad
        importlib.reload(ad)
        out = ad.run_question("q")
        assert out["template"] == "driver_season_statistics" and out["rows"] == [{"driver": "A B", "wins": 8}]
        ctx = ad.explain_case({"driver": "Lando Norris", "race": "2024 Miami Grand Prix"})
        assert ctx["predicted_class"] == "not podium" and ctx["actual"] == "P1" and len(ctx["graph_facts"]) == 2 and ctx["features"][0]["shap"] == 0.5
        assert ctx["global_importance"][0]["label"] == "Starting grid position"
        build_explanation_prompt(ctx)                                     # the context is accepted by the prompt builder
    finally:
        for k, v in saved.items():
            sys.modules.pop(k, None)
            if v is not None:
                sys.modules[k] = v


def test_available_models_lists_ids_from_the_provider():
    from llm_layer.providers import available_models
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": "b-model"}, {"id": "a-model"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    ids = available_models(ModelSpec("m", "ollama", "x", base_url=f"http://127.0.0.1:{server.server_port}/v1"))
    server.shutdown()
    assert ids == ["a-model", "b-model"]
    assert available_models(ModelSpec("m", "ollama", "x", base_url="http://127.0.0.1:9/v1")) == []


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as exc:                  # noqa: BLE001
            failed += 1
            print("FAIL", name, "->", repr(exc))
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
