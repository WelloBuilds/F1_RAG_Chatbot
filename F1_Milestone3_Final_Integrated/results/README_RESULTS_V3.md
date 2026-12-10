# V3 result status

- `compare_records.jsonl`, `shots_records.jsonl`, and `improve_records.jsonl` contain the original real Groq answers/prompts/latency/token counts.
- Their metric fields and summary files were **rescored without API calls** using the V3 evaluator:
  - question-focused runtime gold fields (values still come from the retrieved rows),
  - conservative named-entity faithfulness checking,
  - geographic race-name paraphrase normalization.
- `error_analysis.csv` was regenerated from the corrected metrics.
- `qualitative_sheet.csv` is intentionally still blank in the two human-fluency columns and human causal-language column. Two real raters must fill them manually.
- `qa_end_to_end.jsonl` is the pre-V3 integrated run. It is structurally useful but contains 21 GPT-OSS 20B API fallbacks caused by provider quota. **Rerun `python -m evaluation.end_to_end_qa` after applying V3**; the runner now defaults to Qwen 27B + GPT-OSS 120B. Then rerun `python -m evaluation.error_analysis`.
