# For Member 4 - how to use the LLM layer (you never call a model yourself)

Copy the `llm_layer/` folder, `models.json`, `.env.example` (rename to `.env`, add the key) into the app repo.
Nothing else from Member 3 is needed to run the application (`metrics.py` / `textmatch.py` / `evaluation/` are only for the report).

```python
from llm_layer.service import LLMService
from llm_layer.logging_utils import TurnLogger

service = LLMService("models.json", logger=TurnLogger("logs/turns.jsonl"))   # keys are read from .env / environment
service.model_ids()            # ids for the two drop-downs, e.g. ["groq/llama-8b", ...]
service.model_label(model_id)  # friendly name

# 1) in-domain question: ONE call gives both columns (same prompt, same rows)
a, b = service.compare(question=text, intent=intent, entities=entities, rows=rows,       # rows = list of dicts from Member 2's template
                       scope_note=scope_note, template=template_name, model_a=id_a, model_b=id_b,
                       log_context={"user_message": raw_user_text, "cypher": cypher, "params": params})
for r in (a, b):
    r.model_id      # label the column with this
    r.text          # the answer, or the direct reading of the rows if the call failed / no key / no rows
    r.ui_message    # "API connection error" after a failed call (show ONLY this as the error), else None
    r.status        # ok | no_key | error | empty_results | out_of_scope

# 2) empty rows -> compare/answer already return "The knowledge graph has no data for that question." without calling any model

# 3) out-of-domain or unanswerable question: no retrieval trace, no model call
r = service.refuse(text);  r.text      # "I don't have the knowledge to answer that ..."

# 4) clarification turns / refusals are not logged by the service: log them yourself
service.log_turn(user_message=text, intent=intent, entities=entities, answer=clarifying_question)

# 5) prediction view: explanation next to the SHAP plot (ctx format: see README_MEMBER3.md)
r = service.explain(ctx, model_id)     # r.text, r.ui_message, same rules as above
```
Notes: show `r.ui_message` only when it is not None, and never show raw error text. Rows may contain Neo4j `Date` objects - they are handled.
