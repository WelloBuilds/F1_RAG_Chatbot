"""The public face of the LLM layer. Member 4's chat and prediction views call these functions; they never talk to a model directly.

    service = LLMService("models.json", logger=TurnLogger("logs/turns.jsonl"))
    result  = service.answer(question=..., intent=..., entities=..., rows=..., model_id="groq/llama-8b")
    pair    = service.compare(question=..., intent=..., entities=..., rows=..., model_a="...", model_b="...")
    expl    = service.explain(ctx, model_id="...")

Rules enforced here: the model only ever receives the retrieved rows; empty results never reach a model; a failed call shows ONLY
"API connection error" and the answer falls back to a direct reading of the rows; keys are read from the environment.
"""
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from .config import ModelSpec, load_dotenv, load_models
from .fallback import API_ERROR_MESSAGE, NO_DATA_MESSAGE, OUT_OF_SCOPE_MESSAGE, direct_reading, direct_reading_explanation
from .logging_utils import TurnLogger
from .prompts import PromptBundle, build_explanation_prompt, build_grounded_prompt
from .providers import PROVIDERS, LLMResponse
from .templates_info import scope_for


@dataclass
class AnswerResult:
    model_id: str
    text: str                                # what the interface shows as the answer (model text, or the fallback wording)
    status: str                              # "ok" | "no_key" | "error" | "empty_results" | "out_of_scope"
    used_fallback: bool = False
    ui_message: Optional[str] = None         # "API connection error" after a failed call, otherwise None
    prompt: str = ""
    latency_s: float = 0.0
    input_tokens: Optional[int] = None
    output_tokens: Optional[int] = None
    tokens_estimated: bool = False
    raw_error: str = ""                      # technical detail for the log only, never shown to the user
    style: str = "zero_shot"
    improvement: Optional[str] = None

    @property
    def from_model(self) -> bool:
        return self.status == "ok"


class LLMService:
    def __init__(self, models=None, logger: Optional[TurnLogger] = None, dotenv: str = ".env"):
        load_dotenv(dotenv)                                       # keys live in the environment / an uncommitted .env file
        if isinstance(models, (str, bytes)) or hasattr(models, "__fspath__"):
            models = load_models(models)
        self.models: Dict[str, ModelSpec] = models or {}
        self.logger = logger

    # ---- low level -------------------------------------------------------------------------------------
    def generate(self, bundle: PromptBundle, model_id: str) -> LLMResponse:
        spec = self.models.get(model_id)
        if spec is None:                                          # unknown model id: treat like a failed call instead of crashing the app
            return LLMResponse(False, kind="error", error=f"unknown model id '{model_id}'")
        try:
            return PROVIDERS[spec.provider].chat(spec, bundle.messages(spec.supports_system_role))
        except Exception as exc:                                  # a provider bug must never crash the interface
            return LLMResponse(False, kind="error", error=f"{type(exc).__name__}: {exc}")

    def model_ids(self) -> List[str]:
        """The ids to show in the two model drop-downs of the chat view."""
        return list(self.models)

    def model_label(self, model_id: str) -> str:
        return self.models[model_id].display if model_id in self.models else model_id

    def log_turn(self, **fields):
        """Log a turn that did not call a model (refusal, clarification question, empty result handled elsewhere)."""
        return self.logger.log(**fields) if self.logger else None

    def _finish(self, response: LLMResponse, model_id: str, bundle: PromptBundle, fallback_text: str, style: str, improvement) -> AnswerResult:
        if response.ok:
            return AnswerResult(model_id, response.text, "ok", False, None, bundle.text, response.latency_s, response.input_tokens,
                                response.output_tokens, response.tokens_estimated, "", style, improvement)
        failed = response.kind == "error"
        return AnswerResult(model_id, fallback_text, response.kind, True, API_ERROR_MESSAGE if failed else None, bundle.text, response.latency_s,
                            None, None, False, response.error, style, improvement)

    def _log(self, result: AnswerResult, question, intent, entities, template, rows, log_context):
        if not self.logger:
            return
        context = log_context or {}
        self.logger.log(user_message=context.get("user_message", question), intent=intent, entities=entities,
                        template=template or context.get("template"), cypher=context.get("cypher"), params=context.get("params"),
                        retrieved_results=rows, prompt=result.prompt, answer=result.text, model=result.model_id, latency_s=result.latency_s,
                        input_tokens=result.input_tokens, output_tokens=result.output_tokens, status=result.status,
                        used_fallback=result.used_fallback, style=result.style, improvement=result.improvement, error=result.raw_error)

    # ---- grounded answers (section 3.a) ---------------------------------------------------------------
    def build_prompt(self, question, intent, entities, rows, scope_note="", style="zero_shot", improvement=None, template=None) -> PromptBundle:
        return build_grounded_prompt(question, intent, entities, rows, scope_note, style, improvement, template=template)

    def answer(self, *, question: str, intent: str, entities: Dict[str, Any], rows: List[Dict[str, Any]], model_id: str, scope_note: str = "",
               style: str = "zero_shot", improvement: Optional[str] = None, template: Optional[str] = None,
               bundle: Optional[PromptBundle] = None, log_context: Optional[Dict[str, Any]] = None) -> AnswerResult:
        if not rows:                                              # nothing retrieved: say so, never ask a model to fill the gap
            result = AnswerResult(model_id, NO_DATA_MESSAGE, "empty_results", False, None, "", 0.0, 0, 0, False, "", style, improvement)
            self._log(result, question, intent, entities, template, rows, log_context)
            return result
        bundle = bundle or self.build_prompt(question, intent, entities, rows, scope_note, style, improvement, template)
        response = self.generate(bundle, model_id)
        fallback = direct_reading(rows, scope_for(template or intent, scope_note))
        result = self._finish(response, model_id, bundle, fallback, style, improvement)
        self._log(result, question, intent, entities, template, rows, log_context)
        return result

    def compare(self, *, model_a: str, model_b: str, **kwargs) -> Tuple[AnswerResult, AnswerResult]:
        """Two models, the SAME prompt and the SAME retrieved rows (what the chat shows side by side)."""
        rows = kwargs["rows"]
        bundle = None
        if rows:
            bundle = self.build_prompt(kwargs["question"], kwargs["intent"], kwargs["entities"], rows, kwargs.get("scope_note", ""),
                                       kwargs.get("style", "zero_shot"), kwargs.get("improvement"), kwargs.get("template"))
        return (self.answer(model_id=model_a, bundle=bundle, **kwargs), self.answer(model_id=model_b, bundle=bundle, **kwargs))

    def refuse(self, question: str = "", model_id: str = "") -> AnswerResult:
        """Out-of-scope or non-F1 question: fixed refusal, no retrieval trace, no model call."""
        return AnswerResult(model_id, OUT_OF_SCOPE_MESSAGE, "out_of_scope")

    # ---- prediction explanation (section 4.c) ---------------------------------------------------------------
    def explain(self, ctx: Dict[str, Any], model_id: str, style: str = "zero_shot", improvement: Optional[str] = None,
                bundle: Optional[PromptBundle] = None, log_context: Optional[Dict[str, Any]] = None) -> AnswerResult:
        bundle = bundle or build_explanation_prompt(ctx, style, improvement)
        response = self.generate(bundle, model_id)
        result = self._finish(response, model_id, bundle, direct_reading_explanation(ctx), style, improvement)
        self._log(result, f"Explain the prediction for {ctx.get('driver')} at {ctx.get('race')}", "podium_prediction",
                  {"driver": ctx.get("driver"), "race": ctx.get("race")}, "podium_explanation", ctx.get("graph_facts", []), log_context)
        return result
