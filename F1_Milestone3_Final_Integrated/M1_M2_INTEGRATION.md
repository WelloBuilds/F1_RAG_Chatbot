
# Integrating Milestones 1 and 2 into Milestone 3

## Milestone 1

Do not retrain the model in Streamlit.

1. Open `F1_Milestone1_With_M3_Export.ipynb`.
2. Run the notebook from top to bottom.
3. Run the final "Milestone 3 artifact export" cell.
4. Copy the generated `milestone3_artifacts/` files into the M3 project:
   - `podium_model.joblib` -> `artifacts/podium_model.joblib`
   - `feature_schema.json` -> `config/feature_schema.json`
   - `prediction_metadata.json` -> `artifacts/prediction_metadata.json`
   - `global_shap_importance.csv` -> `artifacts/global_shap_importance.csv`

Then instantiate:

```python
from adapters.real_prediction_service import Milestone1PredictionService

prediction_service = Milestone1PredictionService(
    "artifacts/podium_model.joblib",
    "artifacts/global_shap_importance.csv",
)
```

The service calls only `predict_proba()` and SHAP. It never calls `fit()`.

## Milestone 2

`Create_kg.py` is a one-time graph builder. The Streamlit app should not call it per request.

For Kaggle, `neo4j://localhost:7687` refers to the Kaggle container, not Neo4j Desktop on your PC. Use a remote Neo4j deployment such as Aura.

Create the graph once against the remote database using the same Milestone 2 CSVs and `Create_kg.py`.

Then the M3 application simply connects:

```python
from adapters.neo4j_graph_client import Neo4jGraphClient

graph = Neo4jGraphClient()
print(graph.health_check())
```

Expected:

```python
{
    "nodes": 51113,
    "relationships": 163510,
    "expected_nodes": 51113,
    "expected_relationships": 163510,
    "matches_milestone2": True,
}
```

## Where Member 4 stops

Member 4 owns the orchestration/UI. The final adapters from the other team members should be plugged into the existing controller contracts:

- Member 1: intent classifier + entity extractor
- Member 2: retrieval templates + prediction/explanation service
- Member 3: grounded LLM service
- Member 4: session/cache/controller/logging/trace/Streamlit/validation

The two files in `adapters/` here are integration helpers so the M1 artifact and M2 graph can be connected without putting their full old code inside `app.py`.
