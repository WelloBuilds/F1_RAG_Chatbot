# V3 hotfix summary

This patch addresses the issues found during the live Streamlit acceptance test and the evaluation audit.

## Integration/session fixes

1. **Fresh question no longer inherits stale slots.**
   - Fresh in-domain question -> replace cached entities with this turn's entities.
   - True follow-up/pronoun -> merge only the slots named by the new turn.
   - A new year removes an old year range and vice versa.
2. **Ambiguity replies accept unique short aliases.**
   - `max`, `Max Verstappen`, or option number resolve Max Verstappen.
   - `Michael`, `I meant Michael`, or the option number resolve Michael Schumacher.
   - Shared surname `Schumacher` remains ambiguous by design.
3. **Pending clarification no longer traps unrelated questions.**
   - An OOS question is answered as OOS without clearing the pending clarification/cache.
   - A complete new F1 question abandons the old clarification and starts normally.
4. **Prediction output is persistent and visibly rendered.**
   - Prediction/SHAP state survives Streamlit reruns.
   - A top-contribution table appears immediately.
   - SHAP plot is shown when available, with bar-chart fallback.
   - LLM explanation is cached per selected explanation model.
5. **UI defaults avoid the quota-limited 20B model for interactive acceptance testing.**
   - Chat defaults: Qwen 27B + GPT-OSS 120B when available.
   - Prediction explanation defaults to GPT-OSS 120B.

## Evaluation fixes

1. **Correctness is question-focused, not row-completeness.**
   - `evaluation/gold_specs.py` stores only *column names* that answer each curated question.
   - Factual values still come from the live/template-generated rows.
   - Multi-row/list questions can require every returned row.
   - Runtime row count supports count questions such as switched-driver count.
2. **Faithfulness false positives reduced.**
   - Ordinary capitalized sentence starters are not treated as hallucinated entities.
   - Numeric grounding remains strict.
   - Multi-word proper names remain checkable.
   - Common race-name adjective/place paraphrases are normalized (e.g. Australian -> Australia).
3. **No need to repay API quota after metric changes.**
   - `python -m evaluation.run_eval rescore ...` recomputes metrics from saved answers without model calls.
4. **Error analysis now reports exact missing facts / unsupported values and also records end-to-end API fallbacks.**
5. **End-to-end runner defaults to Qwen 27B + GPT-OSS 120B** for a cleaner rerun after the previous 20B daily quota exhaustion.
6. **Feature-schema warning corrected** to reflect that training-derived defaults are now embedded.

## Validation

```text
33 tests passed
```

The saved real model outputs were rescored without API calls. Corrected baseline comparison:

| Model | Correct | Faithful | Refusal | Fidelity |
|---|---:|---:|---:|---:|
| GPT-OSS 20B | 0.97 | 1.00 | 0.00 | 0.60 |
| GPT-OSS 120B | 1.00 | 1.00 | 0.00 | 0.60 |
| Qwen 3.8 27B | 0.97 | 1.00 | 1.00 | 1.00 |

The corrected comparison now leaves only two genuine QA correctness failures in the baseline records rather than penalizing concise correct answers for not repeating every retrieved column.

## Still manual / live

- The 120 qualitative answers still require **two real human fluency scores** and a human causal-language judgement.
- Rerun `evaluation.end_to_end_qa` in Kaggle with Groq access, then rerun `evaluation.error_analysis` so the old 20B quota fallbacks are replaced with final live evidence.
