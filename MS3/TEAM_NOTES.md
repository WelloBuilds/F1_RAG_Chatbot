# Things found in Member 2's package (for the team, before the evaluation)

1. **`milestone3_artifacts/` is not in the zip** (`metadata.json`, `podium_xgboost.json`, `global_shap_importance.csv`). `prediction.py`, `explainer.py`, `prediction_service.py` and `feature_engineering.py` all load it, so nothing in the prediction path can run without it. It must be in the final repository.
2. **`config.txt` contains the real Neo4j Aura address, user name and password.** The repository becomes public during the evaluation. Put a placeholder in the committed `config.txt` (the Milestone 2 format is fixed: URI, USERNAME, PASSWORD, DATABASE) and keep the real one local; change the Aura password afterwards if it was ever pushed.
3. **`nlu.py` (Member 1) is not in the zip**; `main.py` and the adapter import it.
4. **`main.process_question` does not return the template name**; the adapter calls `analyze` and `retrieve` itself to keep it (the template name is required in the log).
5. **`prediction_service` returns only the top 3 positive and top 3 negative SHAP contributions**; `explainer.explain_prediction` also computes `all_contributions` (all 26). One line in `_run_prediction` (`"all_contributions": explanation["all_contributions"]`) would avoid computing SHAP twice; the adapter works either way.
6. **SHAP values are in log-odds, not probability points.** The explanation prompt now carries the unit so the model does not call +0.5 "50 percentage points". Say the same in the report.
7. Her column names are lower-case (`average_finish`, `driver1_finished_ahead`, `reliability_percentage` = 0 to 100). `templates_info.py` now knows all of them.
8. Her 8 graph intents + `podium_prediction` + `out_of_scope` are exactly the 10 intents the milestone needs; `questions_real_template.json` has 4 questions for each, written for her templates (the pit-stop template needs a driver, the qualifying template a driver or a race).
