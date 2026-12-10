# START HERE — Final Milestone 3 Kaggle Runbook

## What you actually need
You do **not** need to rebuild the project by hand. Use the final ZIP as the project source.

Attach only:
1. `F1_Milestone3_Final_Integrated.zip`
2. One F1 CSV dataset folder that contains all of:
   `seasons.csv`, `status.csv`, `circuits.csv`, `constructors.csv`, `drivers.csv`, `races.csv`, `results.csv`, `qualifying.csv`, `pit_stops.csv`, `driver_standings.csv`, `constructor_standings.csv`.

The ZIP already contains the M1 trained XGBoost model, metadata, SHAP importance, feature schema/defaults, M2 graph builder/retrieval/prediction code, M1 NLU, M3 LLM layer, M4 Streamlit integration, tests, evaluation scripts, and report draft.

## Phase 1 — Create/prepare Neo4j Aura
If you already have an Aura database containing the Milestone 2 graph, keep it. Otherwise create an AuraDB instance and save its URI, username, and password.

In Kaggle, add secrets named:
- `NEO4J_URI`
- `NEO4J_USERNAME`
- `NEO4J_PASSWORD`
- optional `NEO4J_DATABASE`
- `GROQ_API_KEY`
- `NGROK_TOKEN` (only needed to expose Streamlit)

## Phase 2 — Open the launcher
Import/open `kaggle_launcher.ipynb` as a Kaggle notebook. Add the final project ZIP and F1 CSV dataset as notebook inputs. Turn Internet ON.

Run the notebook top to bottom.

### Graph build rule
Start with `BUILD_GRAPH=False`.
- If the health cell reports `51113` nodes and `163510` relationships, the graph is ready.
- If Aura is empty, set `BUILD_GRAPH=True`, run that cell once, verify the exact totals, then change it back to `False`.
- If Aura has other/wrong data, use a clean Aura database rather than mixing it with this graph.

## Phase 3 — Verification
The launcher runs:
- live Neo4j connection test;
- Member 2's DB-backed template tests;
- Member 2's 40-pattern intent/template retrieval test;
- 24 local integration tests;
- 5 real saved-XGBoost + SHAP prediction smoke cases.

Do not continue to the report evaluation until these pass.

## Phase 4 — Generate final evaluation evidence
Change:
`RUN_REAL_EVALUATION = False`
into:
`RUN_REAL_EVALUATION = True`

Run that cell. It creates real graph-grounded evidence under `results/` and `evaluation/data/items_real.jsonl`.

Expected key outputs include:
- `compare_records.jsonl`
- `compare_summary.md/json`
- `shots_records.jsonl`
- `shots_summary.md/json`
- `shots_flips.md`
- `improve_records.jsonl`
- `before_after.md`
- `qualitative_sheet.csv`
- `qa_end_to_end.jsonl`
- `error_analysis.csv`

The five prediction evaluation items inside `items_real.jsonl` are enriched with the actual finish and facts from races strictly before the scored race.

## Phase 5 — Human qualitative ratings
Open `results/qualitative_sheet.csv` in Excel/Google Sheets.
Two human raters must fill the blank fluency-rating columns, and the human causal-language judgement must be completed. Do not fabricate these values.

Save the completed file back as `qualitative_sheet.csv`.

## Phase 6 — Streamlit demonstration
Add `NGROK_TOKEN` if you have not already. Run the final launcher cell and open the printed URL.

Demonstrate at least:
- a normal graph question;
- a follow-up changing only the year;
- an ambiguous driver clarification;
- an OOS refusal with no retrieval trace;
- a graph trace with node/edge tables;
- a chat prediction routing into the Prediction view;
- a valid manual prediction;
- an invalid/missing manual input being refused;
- local SHAP next to the grounded LLM explanation.

## Phase 7 — Collect outputs
Run the `Package the generated evidence for download` cell. Download:
`/kaggle/working/F1_M3_FINAL_EVIDENCE.zip`

Also save a Kaggle Notebook version with **Save & Run All** once the final run is stable.

## Phase 8 — Final report/repository
Update `report/Milestone3_Report_Draft.md` with the real tables/results from the downloaded evidence ZIP. Add the two-human qualitative results and short error analysis. Export the report to the required final format.

Create/use Git branch `Milestone3`. Commit source code, configuration/schema, evaluation scripts, real non-secret result files, README, and final report. Do not commit `.env`, API keys, passwords, `.pyc`, `__pycache__`, or broken/stale duplicates.

## Important: where Milestone 1 and Milestone 2 go
You do **not** attach the old M1 notebook or M2 code separately to the final Kaggle run.
- M1 runtime artifacts are already inside `member2/milestone3_artifacts/` and `config/`.
- M1 feature-building logic is already inside `member2/feature_engineering.py`.
- M2 graph-building code is already inside `setup/Create_kg.py` and `setup/build_aura_graph.py`.
- M2 retrieval is already inside `member2/queries.py` / `member2/retrieval.py`.
- The only external part needed from the earlier milestones is the original F1 CSV source data, plus the final Aura graph built from it.

## Important launcher fix (2026-12-10)

Use `kaggle_launcher.ipynb` from this package. It now supports Kaggle's already-extracted dataset mount,
collects CSVs even when attached separately, runs the Aura builder as a Python module to avoid the
third-party `setup` package name collision, and splits final evaluation into resumable stages.
