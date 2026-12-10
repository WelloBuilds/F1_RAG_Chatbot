# Final Submission Checklist

## Code / integration
- [x] Member 1 NLU integrated
- [x] Member 2 parameterized retrieval integrated
- [x] Member 3 grounded LLM layer integrated
- [x] Member 2 saved-model prediction + live SHAP integrated
- [x] Member 4 session/cache/follow-up/clarification/Streamlit integrated
- [x] Same Neo4j KG shared by QA and prediction-support facts
- [x] Final 26-feature schema included
- [x] Training-derived chat defaults + observed ranges included
- [x] Manual mode starts blank and refuses invalid/missing non-nullable values
- [x] Graphical retrieval trace renderer and real graph payload examples included
- [x] Full logging fields implemented

## Local evidence already produced
- [x] 24 code-level integration tests pass
- [x] 5 real saved-model prediction/XAI smoke cases run
- [x] Prediction set contains PODIUM and NON-PODIUM classes

## Must be run with final Aura/API credentials
- [ ] Neo4j health check matches submitted graph
- [ ] Member 2 DB-backed query tests pass
- [ ] `evaluation/data/items_real.jsonl` generated from live templates
- [ ] >=3 real LLM models evaluated on same contexts
- [ ] Zero-shot vs few-shot results generated
- [ ] Before/after weakest-metric improvement generated
- [ ] 30-case end-to-end QA run saved
- [ ] Error analysis CSV generated
- [ ] 5 prediction cases enriched with actual finish + prior graph facts
- [ ] Qualitative sheet generated: 4 questions/intent/model
- [ ] Two human fluency raters fill scores
- [ ] Human causal-language flags filled
- [ ] Final report updated with real result tables

## Repository / submission
- [ ] Branch named `Milestone3`
- [ ] README reviewed
- [ ] No API keys/passwords committed
- [ ] Stale `.pyc` and broken duplicate source files excluded
- [ ] Final report exported/submitted
