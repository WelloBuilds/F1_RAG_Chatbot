# Milestone 3 — Formula 1 Graph-RAG Assistant

> Draft assembled from the integrated code and supplied artifacts. Sections marked **RUN REQUIRED** must be populated from the final Kaggle/Aura/API evaluation; no mock numbers should be reported.

## 1. Architecture

```text
User
  |
  v
Member 4 Streamlit / session controller
  |
  +--> Member 1: hybrid intent classification + entity extraction
  |        |
  |        +--> session cache / clarification / follow-up merge
  |
  +--> Member 2: deterministic parameterized Cypher retrieval
  |        |
  |        +--> unchanged Milestone 2 Neo4j KG
  |
  +--> Member 3: grounded LLM answer generation
  |        +--> same retrieved rows/prompt for two selected models
  |
  +--> Chat UI + retrieval trace + logging

Prediction route
  |
  +--> Member 4 validation / chat prefill / manual input
  +--> Member 2 leakage-safe 26-feature reconstruction
  +--> frozen Milestone 1 XGBoost (threshold 0.81)
  +--> live local SHAP + global SHAP
  +--> same Neo4j KG for prior facts + actual finish
  +--> Member 3 grounded explanation
```

## 2. Intent and entity layer

The deployed system uses 10 labels: eight graph intents, `podium_prediction`, and `out_of_scope`. Member 1 provides rule-based and embedding-similarity classifiers plus a hybrid. Member 4 owns session reuse, pronoun/follow-up state, and clarification.

### Intent-classifier evaluation supplied by Member 1

| Classifier | Set | N | Accuracy | Abstention | Accuracy when answered |
|---|---|---:|---:|---:|---:|
| rule | test split | 38 | 1.000 | 0.000 | 1.000 |
| rule | whole set | 62 | 1.000 | 0.000 | 1.000 |
| embed | test split | 38 | 0.868 | 0.000 | 0.868 |
| embed | whole set | 62 | 0.903 | 0.000 | 0.903 |
| hybrid | test split | 38 | 1.000 | 0.000 | 1.000 |
| hybrid | whole set | 62 | 1.000 | 0.000 | 1.000 |

The rule and hybrid results are optimistic because the supplied Member 1 source notes that rule patterns were written while inspecting the labelled questions. This limitation should be stated explicitly.

See `report/deployed_intent_table.csv` and `artifacts/member1/confusion_*.png`.

## 3. Graph retrieval

The integrated runtime uses Member 2's 18 parameterized Cypher templates wherever available. An adapter translates Member 1's broad intent names/slots to Member 2's names/parameters. Compatibility templates cover milestone-required cases absent from the current Member 2 library (for example race podium lists, pole/Q3 queries, circuit-only history, and race-level pit-stop aggregates). User text is never concatenated into Cypher.

Database-backed regression tests are under `tests_db/`. The final run should record the pass/fail summary against the submitted Aura/Neo4j instance.

**RUN REQUIRED:** execute `python tests_db/test_all_intents.py` and `python tests_db/test_queries.py` with the final Neo4j credentials and include the summaries.

## 4. LLM layer

Three current Groq models are configured for the final comparison: GPT-OSS 20B, GPT-OSS 120B, and Qwen 3.8 27B. The same retrieved rows and grounded prompt are sent to both models selected in the UI. The service logs prompts, answers, model IDs, latency, and token counts; API failures display only `API connection error` and fall back to a direct reading of retrieved facts.

**RUN REQUIRED:** build `evaluation/data/items_real.jsonl` from live Neo4j and run:

```bash
python -m evaluation.run_eval all \
  --items evaluation/data/items_real.jsonl \
  --models models.json \
  --model-ids groq/gpt-oss-20b groq/gpt-oss-120b groq/qwen-27b \
  --out-dir results
```

Insert `results/compare_summary.*`, `shots_summary.*`, `before_after.md`, and the completed two-rater `qualitative_sheet.csv` here.

## 5. Prediction and XAI

The final prediction artifacts are bundled in `member2/milestone3_artifacts/`. Metadata defines the exact 26 pre-race features, XGBoost model, and threshold 0.81. The application never calls `fit()`. Member 2's feature builder reconstructs historical rows with the same leakage-safe rules; Member 4 also supports direct manual entry.

Chat defaults were derived from **22,459 training rows (year <= 2019)** and stored in `config/feature_defaults.json`. Data-wide historical ranges are stored alongside them and used for UI validation where no semantic upper bound exists. Manual mode starts blank and refuses missing non-nullable values; chat-prefilled mode uses visible gray defaults only for fields not supplied/derived.

### Saved-model smoke cases

| ID | Driver | Race | Probability | Predicted class |
|---|---|---|---:|---|
| PR01 | Lewis Hamilton | British Grand Prix 2021 | 0.940 | PODIUM |
| PR02 | Max Verstappen | Bahrain Grand Prix 2023 | 0.947 | PODIUM |
| PR03 | Lando Norris | Miami Grand Prix 2024 | 0.730 | NON-PODIUM |
| PR04 | Charles Leclerc | Monaco Grand Prix 2023 | 0.564 | NON-PODIUM |
| PR05 | Yuki Tsunoda | Bahrain Grand Prix 2023 | 0.048 | NON-PODIUM |

This five-case smoke set contains at least one predicted podium and one predicted non-podium and uses the real saved model + live SHAP.

**RUN REQUIRED:** `python -m evaluation.build_real_items` enriches the five prediction cases with actual finish and strictly pre-race Neo4j facts, after which Member 3 evaluates explanation fidelity.

## 6. Streamlit / Member 4 integration

Implemented requirements include persistent session state, cached intent/entities, slot-only replacement, pronoun/follow-up reuse, ambiguity clarification, pending-question resume, OOS cache preservation, complete conversation history, two-model selectors and side-by-side answers, exact model IDs, retrieval trace, graphical subgraph rendering where nodes/edges are available, API fallback, chat-to-prediction navigation, manual/chat prediction modes, 26-feature validation, actual-finish display, local SHAP plot, and grounded LLM explanation.

## 7. Logging

Every LLM model call is logged separately with user message, intent, entities, template, Cypher, parameters, retrieved rows, prompt, answer, model ID, latency, and token counts. Clarification, rephrase, OOS, and prediction-routing turns are also logged with non-applicable fields empty.

## 8. Test sets and error analysis

- Code-level integration suite: **24 tests currently pass**.
- `evaluation/end_to_end_qa.py`: 30 QA scenarios including ambiguity, follow-ups, OOS, and empty-result cases.
- `evaluation/questions_real.py`: 40 qualitative questions (4 per intent) plus a fifth prediction case.
- `evaluation/error_analysis.py`: combines the real end-to-end and LLM records into the required error categories.

**RUN REQUIRED:** execute the final Kaggle evaluation and insert `results/qa_end_to_end.jsonl` and `results/error_analysis.csv` findings.

## 9. Limitations

- Official championship standings are not nodes/tables in the unchanged Milestone 2 KG; questions that require unavailable official standings are refused rather than reconstructed as if they were graph facts.
- Member 1's name matching has documented hand-written aliases/OOS patterns and known ambiguous-name limitations.
- Historical automatic prediction requires a driver/race entry present in the attached CSV data; future races use the editable pre-race feature form.
- LLM availability depends on provider/API access. API failures are surfaced only as `API connection error`, with deterministic factual fallback.

## 10. Final submission evidence

Before submission, run `kaggle_launcher.ipynb` with `RUN_REAL_EVALUATION=True`, complete the two human fluency/causal ratings in `results/qualitative_sheet.csv`, and copy the generated result tables/analysis into this report.
