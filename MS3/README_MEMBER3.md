# Member 3 - LLM layer (Milestone 3, section 3 + the LLM part of section 6)

The language model **only turns retrieved facts into sentences**. It never writes Cypher, never sees empty results, and never
answers from its own memory. Everything it is allowed to say is in the prompt.

## Folder map (what every file does)

| File | What it does, in one line |
|---|---|
| `llm_layer/service.py` | **The only door.** Member 4's chat/prediction views call `LLMService`: `answer`, `compare` (two models, same prompt), `explain`, `refuse`, `log_turn`. Handles empty results, failed calls, fallbacks, logging. |
| `llm_layer/prompts.py` | Builds the prompts: Persona (system) + Context + Task (user), zero-shot or few-shot, plus the optional "improvement" rules. One builder for grounded answers, one for prediction explanations. |
| `llm_layer/providers.py` | Sends the prompt to Groq / OpenRouter / Hugging Face / Ollama (all OpenAI-style, standard library only). Retries rate limits, measures latency and tokens, never raises, never leaks the key. Also the offline `mock` provider. |
| `llm_layer/config.py` | `ModelSpec`, reads `models.json`, loads keys from environment variables or an uncommitted `.env`. |
| `llm_layer/context.py` | Turns rows/entities/values into text (one place, so prompt, fallback and metrics all see identical text). Also picks the top-k SHAP contributions. |
| `llm_layer/fallback.py` | The fixed messages ("API connection error", "no data", out-of-scope refusal) and the "direct reading" of rows/explanations used when the model is unavailable. |
| `llm_layer/templates_info.py` | Plain-language scope sentences ("Grand Prix results only...") and column meanings that go into the prompt. |
| `llm_layer/logging_utils.py` | Writes one JSON line per turn with every field the milestone lists (3.b). |
| `llm_layer/metrics.py` | The evaluation metrics: correctness, faithfulness, out-of-scope refusal, explanation fidelity, causal-language flag. |
| `llm_layer/textmatch.py` | Helpers for the metrics: find numbers/names/times in an answer, compare with the context. |
| `llm_layer/mock_models.py` | Fake models (faithful, sloppy, terse, bluffer, failing) used ONLY to test the pipeline offline. |
| `evaluation/items.py` | The evaluation item format + loader/saver + `build_items_from_pipeline` (rows come from Member 2's templates). |
| `evaluation/runner.py` | Runs models over items, scores every answer, builds the summary table, finds the weakest metric, counts items that flipped. |
| `evaluation/run_eval.py` | The command line: `compare`, `shots`, `improve`, `sheet`, `all`. |
| `evaluation/analysis.py` | Error analysis by stage, scoring of the filled qualitative sheet (means, agreement, kappa), name coverage check, report-table collector. |
| `evaluation/member2_adapter.py` | Calls Member 1/2's real functions (`nlu.analyze`, `retrieval.retrieve`, `prediction_service`, `explainer`) and turns their output into evaluation items / the explanation context. Also fetches the pre-race graph facts with `before_date` = the race date (her Cypher uses `<`, strictly before). |
| `evaluation/build_real_items.py` + `data/questions_real_template.json` | Builds the REAL items from Member 2's pipeline and the prediction module (42 real question texts + 5 explanation cases to start from), then checks the milestone's counts. |
| `REPORT_MEMBER3.md` | Draft of your report section; only the `<<FILL>>` parts need your real numbers. |
| `evaluation/make_fixture.py` + `data/items_fixture.jsonl` | 47 INVENTED dry-run items (fictional drivers/teams) so everything can be tested without Neo4j or keys. |
| `models.json` / `models_mock.json` | The real model list (Groq x3 (GPT-OSS 20B/120B, Qwen 27B) + optional Ollama) / the offline test list. |
| `tests/test_llm_layer.py` | 30 offline tests (incl. the real HTTP code against a local fake server). |
| `.env.example`, `.gitignore` | Where keys go (never committed) / what is not committed. |

## How to run

```
cp .env.example .env            # put GROQ_API_KEY=... inside (never commit .env)
python tests/test_llm_layer.py  # or: python -m pytest tests -q
python -m evaluation.run_eval all --dry-run                          # offline proof that the pipeline works
python -m evaluation.run_eval all --items path/to/real_items.jsonl   # the REAL evaluation (needs keys)
```
Outputs go to `results/`: `compare_summary.md|csv|json`, `shots_summary.md`, `shots_flips.md`, `before_after.md`, `qualitative_sheet.csv`, plus the
raw per-answer records (`*_records.jsonl`: prompt, answer, latency, tokens, every metric flag - useful for the error analysis).

## Real evaluation, step by step (each step is one command)
```
# 0  keys
cp .env.example .env                        # add GROQ_API_KEY (free key from console.groq.com)
# 1  real items (needs Member 2's pipeline + the prediction module; two plain Python functions, see build_real_items.py)
python -m evaluation.build_real_items --pipeline evaluation.member2_adapter:run_question --explain evaluation.member2_adapter:explain_case
#    (run it from the folder that contains Member 1's nlu.py and Member 2's files, or set MEMBER2_DIR=that folder; Neo4j must be reachable)
#    -> prints what is missing (>= 30 QA items, >= 5 explanation cases with a podium AND a non-podium, 4 sheet items per intent)
python -m evaluation.run_eval coverage --items evaluation/data/items_real.jsonl     # Member 2's names covered by the prompt wording?
# 2  run everything (safe to re-run: good answers are cached, failed calls are repeated)
python -m evaluation.run_eval all --items evaluation/data/items_real.jsonl
# 3  two raters fill results/qualitative_sheet.csv (fluency 1-5, causal-language column), then:
python -m evaluation.run_eval sheetscore && python -m evaluation.run_eval report
# 4  paste results/report_tables.md into REPORT_MEMBER3.md and fill the <<FILL>> parts
```
Rate / daily token limit hit? Run the same command again later (or `--model-ids` for one model). Check the model names in `models.json` against the provider's list on the day.

## Explanation context (`ctx`) format - Member 2 builds it, `prompts.build_explanation_prompt` reads it
```
{"driver": "Lando Norris", "race": "2024 Miami Grand Prix", "probability": 0.62, "threshold": 0.35, "predicted_class": "podium",   # class optional
 "actual": "P1" or None, "top_k": 3,
 "features": [{"name": "grid", "label": "Grid position", "value": 2, "shap": 0.41, "aliases": ["starting position"]}, ...],   # ALL model features
 "global_importance": [{"label": "Grid position", "importance": 0.42}, ...],     # Milestone 1 SHAP findings
 "graph_facts": ["... only races strictly BEFORE this race ..."]}                  # strings or row dicts
```
`aliases` matter: the fidelity metric only recognises a feature by its label, its name, or an alias.

## What the metrics mean (and their honest limits)
All are **regular-expression heuristics, not a model**; every flag is stored per answer so you can check it by hand.
* **Correctness** - gold = the names and numbers of the first 3 retrieved rows (never hand-written). Whole numbers must match exactly, decimals to 2 places, `%` accepted. A name counts if the full name or its distinctive surname/team word appears.
* **Faithfulness** - every number and every Capitalised word in the answer must exist in the context (question, entities, rows, scope, column meanings). Limits: a capitalised sentence-opening word the list does not know (e.g. "Looking") is flagged although harmless; a hallucinated name that starts a sentence is also checked, but numbers written as words above twenty are not understood.
* **Out-of-scope / empty refusal** - the answer must contain a recognised "I don't have the knowledge / insufficient / no data" phrase and invent nothing.
* **Explanation fidelity** - passes only if the answer names ALL top-3 SHAP features (recall), names no feature outside the listed contributions (precision) and describes the direction (up/down) correctly for each. Direction is read from keywords, so unusual wording can be misjudged.
* **Causal language** - keyword hint only ("because", "caused", "due to"...); the qualitative sheet has the human flag.
* A list-valued column (e.g. a list of 11 driver names) makes all of them "gold": a model that summarises will be marked incorrect. Use `gold` overrides in the item if that is not what you want.
* Fixture/mocked numbers prove the plumbing only. **Never put them in the report.**
