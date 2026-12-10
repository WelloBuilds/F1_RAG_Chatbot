# Formula 1 Graph-RAG — Milestone 3 Final Integrated Project

This repository combines the supplied work of all four members into one Streamlit application and keeps the unchanged Milestone 2 Neo4j graph as the shared factual backend.

## Runtime architecture

```text
User
  |
  v
Member 4 — Streamlit + session/controller
  |
  +--> Member 1 — hybrid intent classification + entity extraction
  |       +--> cache/follow-up/clarification handled by Member 4
  |
  +--> Member 2 — parameterized Cypher retrieval
  |       +--> unchanged Milestone 2 Neo4j KG
  |
  +--> Member 3 — grounded LLM response
  |       +--> same question + same retrieved rows for both selected models
  |
  +--> Chat UI + retrieval trace + logging

Prediction view
  |
  +--> Member 4 manual/chat input validation
  +--> Member 2 leakage-safe 26-feature reconstruction
  +--> frozen Milestone 1 XGBoost model (threshold 0.81)
  +--> live local SHAP + global SHAP
  +--> same Neo4j KG for actual finish + strictly prior facts
  +--> Member 3 grounded prediction explanation
```

## Important integration adapters

Member 1 and Member 2 use different broad intent names. `adapters/member2_bridge.py` translates them without rewriting either member's algorithm:

```text
Member 1                       Member 2
driver_circuit_record   ->    driver_circuit_performance
head_to_head            ->    teammate_head_to_head
race_circuit_facts      ->    race_results
qualifying_grid          ->    qualifying_performance
pit_stops                ->    pit_stop_analysis
season_history           ->    team_changes
```

It also derives Member 2 routing fields such as `driver1`, `start_year`, `end_year`, `metric`, and `question_type`. Compatibility Cypher templates are used only for milestone-required question patterns that are not covered by Member 2's current 18-template library, such as race podium lists, pole/Q3 counts, circuit-only history, and race-level pit-stop aggregates.

## Final prediction artifacts are bundled

```text
member2/milestone3_artifacts/
├── metadata.json
├── podium_xgboost.json
└── global_shap_importance.csv

config/
├── feature_schema.json
└── feature_defaults.json
```

`metadata.json` defines the exact 26-feature order and frozen threshold. The application never calls `fit()`.

`feature_defaults.json` was generated from the same leakage-safe feature definitions using 22,459 Milestone 1 training rows (`year <= 2019`). The file also records observed training and complete-historical ranges. Run `setup/build_feature_defaults.py` to regenerate it from the attached CSV data.

### Prediction input behavior

- **Chat-prefilled mode:** explicit chat values take priority, leakage-safe historical values are shown as derived, and only still-unspecified features receive visible gray training-derived defaults.
- **Automatic historical reconstruction:** legitimate historical missing values remain missing; they are not silently replaced by defaults.
- **Manual mode:** fields start blank. Missing non-nullable or out-of-range inputs are refused and no probability is returned.
- Cross-field checks enforce `quali_missing ↔ quali_pos` and `form_is_debut ↔ n_prior_races` consistency.

## Member 4 implementation

The final application includes persistent Streamlit session state; cached intent, driver(s), constructor, circuit/race and year/range; slot-only replacement; pronoun/follow-up reuse; ambiguous-name clarification; pending-question resume; OOS cache preservation; complete chat history; two model selectors; side-by-side answers with exact model IDs; same-context comparison; retrieval trace; graphical node/edge/relationship rendering; empty-result handling; exact `API connection error` UI behavior with direct factual fallback; chat-to-prediction routing; separate prediction view; 26-feature validation; actual-finish display; live SHAP; and grounded LLM explanation.

## Logging

Member 3 logs each model call separately with user message, intent, entities, template, Cypher, parameters, retrieved results, prompt, answer, model ID, latency, and input/output token counts. Member 4 also logs clarification, rephrase, OOS, and prediction-routing turns.

## Refused / unsupported question types

The system refuses questions outside the supplied KG/model scope instead of guessing. Examples include non-F1 topics, weather, tyre compounds, salaries/contracts, power-unit/aerodynamic details, personal-life questions, penalties/team-radio/safety-car data, and official championship/standings questions where the required standings facts are not part of the unchanged Milestone 2 KG. The exact symbolic OOS patterns are documented in `nlu/member1_nlu.py`.

## Evaluation package

```text
evaluation/
├── questions_real.py          # 4 qualitative questions per intent + fifth prediction case
├── build_real_items.py        # gold rows from live parameterized Cypher at evaluation time
├── run_eval.py                # 3-model, zero/few-shot, before/after, qualitative sheet
├── end_to_end_qa.py           # 30-case full-pipeline QA run
├── prediction_case_smoke.py   # real saved-model + SHAP precheck
└── error_analysis.py          # combined final error-analysis CSV
```

The fixture under `evaluation/data/items_fixture.jsonl` is for dry-run testing only and must not be reported as real evaluation evidence.

### Real final evaluation

With final Neo4j and API credentials configured:

```bash
python -m evaluation.build_real_items
python -m evaluation.run_eval all \
  --items evaluation/data/items_real.jsonl \
  --models models.json \
  --model-ids groq/gpt-oss-20b groq/gpt-oss-120b groq/qwen-27b \
  --out-dir results
python -m evaluation.end_to_end_qa
python -m evaluation.error_analysis
```

The qualitative sheet intentionally leaves the two human fluency scores and human causal-language judgement blank; two people must complete those ratings manually.

### Evaluation metric policy

Correctness is **question-focused**: the real-item specification stores only the names of runtime result columns that directly answer each curated question. The factual gold values themselves are always read from the live/template-generated rows; no answer number is hand-written. Multi-row/list questions may require all returned rows, while count questions can use the runtime row count.

Faithfulness uses strict numeric grounding plus a conservative named-entity heuristic. Ordinary capitalized prose (for example, sentence-opening words) is not treated as a hallucinated entity. Geographic paraphrases such as `Australian Grand Prix` -> `Australia` are treated as grounded variants.

If the real LLM answers have already been generated, metric fixes do **not** require spending API quota again:

```bash
python -m evaluation.run_eval rescore \
  --items evaluation/data/items_real.jsonl \
  --models models.json \
  --model-ids groq/gpt-oss-20b groq/gpt-oss-120b groq/qwen-27b \
  --out-dir results
python -m evaluation.error_analysis
```

The `rescore` command preserves prompts, answers, latency and token counts and refreshes only derived evaluation flags/summaries.

## Tests

Database-independent integration tests:

```bash
PYTHONPATH=. pytest -q tests
```

Current packaged suite: **33 tests passing**.

Database-backed Member 2 regression tests are under `tests_db/` and should be run against the final Neo4j instance.

The real saved-model smoke set can be run with:

```bash
F1_DATA=/path/to/f1/csvs python -m evaluation.prediction_case_smoke
```

It contains five historical cases and verifies that the set includes at least one predicted `PODIUM` and one `NON-PODIUM` case.

## Kaggle

Use `kaggle_launcher.ipynb`.

Attach the final project ZIP and the Formula 1 CSV dataset, enable Internet, and create Kaggle Secrets:

```text
NEO4J_URI
NEO4J_USERNAME
NEO4J_PASSWORD
GROQ_API_KEY
NGROK_TOKEN
```

Optional: `NEO4J_DATABASE`.

For Kaggle, use a remotely reachable Neo4j instance such as Aura. `neo4j://localhost:7687` refers to the Kaggle container, not Neo4j Desktop on your PC.

The prediction artifacts and UI schema/defaults are already bundled in the final ZIP; they do not need to be attached separately.

## Report / submission

`report/Milestone3_Report_Draft.md` is pre-filled with the available evidence and clearly marks the sections that require the final live Kaggle/Aura/API run. `report/FINAL_SUBMISSION_CHECKLIST.md` is the final pre-submission audit.

Create/use the Git branch `Milestone3`, keep credentials out of the repository, and do not commit `.env`, `.pyc`, cache folders, or stale broken duplicate source files.

### Point totals and sprint-era seasons

The unchanged Milestone 2 graph contains `results.csv` race results but does not add `sprint_results.csv` or standings nodes. Therefore exact database regression assertions for season point totals use pre-2021 seasons, where race-result sums equal championship totals. This preserves the submitted M2 schema and avoids silently treating sprint points as graph facts.
