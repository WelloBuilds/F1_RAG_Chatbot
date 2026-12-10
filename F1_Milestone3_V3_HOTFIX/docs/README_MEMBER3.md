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
| `evaluation/make_fixture.py` + `data/items_fixture.jsonl` | 47 INVENTED dry-run items (fictional drivers/teams) so everything can be tested without Neo4j or keys. |
| `models.json` / `models_mock.json` | The real model list (Groq x3 + optional Ollama) / the offline test list. |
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

## Real evaluation checklist
1. Get Member 2's pipeline function and build real items: `items.build_items_from_pipeline(questions, pipeline, "evaluation/data/items_real.jsonl")`
   (>= 30 QA items incl. ambiguous names, follow-ups, empty results, out-of-scope; >= 5 explanation items with one predicted podium and one not;
   4 questions per intent for the qualitative sheet). Explanation items need a `ctx` (format below).
2. Check the model names in `models.json` against the provider's current list. Free tiers have rate and daily token limits: if one model hits them,
   run `--model-ids` one model at a time with a different `--out-dir` each.
3. Run `all`, fill `qualitative_sheet.csv` by hand (two raters), write the tables into the report.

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
* **Correctness** - for the real curated set, each question declares only the runtime result columns that directly answer it; factual values are still extracted from the template rows at evaluation time (never hand-written). Multi-row/list questions may require all rows and count questions may use the runtime row count. Whole numbers must match exactly, decimals may be rounded to 2 places, and `%` is accepted.
* **Faithfulness** - every numeric claim must be supported by the context. Likely named entities are also checked, but ordinary sentence-opening capitalized prose is ignored to avoid false hallucination flags. Common geographic paraphrases from race names (for example Australian -> Australia) are normalized. This remains a heuristic, so per-answer flags stay inspectable.
* **Out-of-scope / empty refusal** - the answer must contain a recognised "I don't have the knowledge / insufficient / no data" phrase and invent nothing.
* **Explanation fidelity** - passes only if the answer names ALL top-3 SHAP features (recall), names no feature outside the listed contributions (precision) and describes the direction (up/down) correctly for each. Direction is read from keywords, so unusual wording can be misjudged.
* **Causal language** - keyword hint only ("because", "caused", "due to"...); the qualitative sheet has the human flag.
* A list-valued column selected by the question-focused gold specification makes all listed entities required when the question explicitly asks for the full list.
* Fixture/mocked numbers prove the plumbing only. **Never put them in the report.**
