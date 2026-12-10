F1 Milestone 3 V3 hotfix

Apply by extracting this ZIP directly over the project root so the relative paths overwrite the old files.

Then run:

  export F1_DATA=/kaggle/input/datasets/malak45/f1-dataset
  python -m pytest tests -q

Rescore existing saved Groq answers WITHOUT new API calls:

  python -m evaluation.run_eval rescore \
    --items evaluation/data/items_real.jsonl \
    --models models.json \
    --model-ids groq/gpt-oss-20b groq/gpt-oss-120b groq/qwen-27b \
    --out-dir results
  python -m evaluation.error_analysis

Final clean integrated QA rerun (uses Qwen 27B + GPT-OSS 120B by default):

  python -m evaluation.end_to_end_qa
  python -m evaluation.error_analysis

Do NOT regenerate qualitative_sheet.csv after humans start filling it.
