from __future__ import annotations
from pathlib import Path
from llm_layer.service import LLMService
from llm_layer.logging_utils import TurnLogger

class Member3LLMBridge:
    """Uses Member 3's public LLMService exactly as documented by Member 3."""
    handles_logging = True

    def __init__(self, models_path="models.json", log_path="logs/turns.jsonl", dotenv=".env"):
        self.service = LLMService(models_path, logger=TurnLogger(log_path), dotenv=dotenv)

    def model_ids(self):
        return self.service.model_ids()

    def model_label(self, model_id):
        return self.service.model_label(model_id)

    def compare(self, *, question, intent, entities, retrieval, model_a, model_b, style="few_shot", improvement=None, raw_user_message=None):
        return self.service.compare(
            question=question,
            intent=intent,
            entities=entities,
            rows=retrieval.rows,
            scope_note=retrieval.scope_note,
            template=retrieval.template,
            model_a=model_a,
            model_b=model_b,
            style=style,
            improvement=improvement,
            log_context={
                "user_message": raw_user_message or question,
                "cypher": retrieval.cypher,
                "params": retrieval.parameters,
                "template": retrieval.template,
            },
        )

    def refuse(self, text):
        return self.service.refuse(text)

    def log_turn(self, **fields):
        return self.service.log_turn(**fields)

    def explain(self, ctx, model_id, style="few_shot", improvement=None, log_context=None):
        return self.service.explain(ctx, model_id, style=style, improvement=improvement, log_context=log_context)
