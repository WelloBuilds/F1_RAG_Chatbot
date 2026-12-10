| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.30 | 0.56 | 0.00 | 0.00 | 0.00 | 0.70 | 592.87 | 375.26 | 0.07 |
| groq/gpt-oss-20b | few_shot | 0.50 | 0.54 | 1.00 | 0.40 | 0.10 | 0.84 | 908.08 | 408.05 | 0.05 |
| groq/gpt-oss-120b | zero_shot | 0.50 | 0.84 | 0.00 | 0.80 | 0.02 | 0.94 | 603.90 | 279.24 | 0.00 |
| groq/gpt-oss-120b | few_shot | 0.44 | 0.70 | 1.00 | 0.80 | 0.02 | 1.19 | 910.05 | 324.59 | 0.00 |
| groq/qwen-27b | zero_shot | 0.34 | 0.76 | 0.25 | 1.00 | 0.02 | 0.76 | 584.17 | 74.32 | 0.00 |
| groq/qwen-27b | few_shot | 0.34 | 0.62 | 1.00 | 0.40 | 0.07 | 0.74 | 937.17 | 73.49 | 0.00 |

Items that flipped between zero-shot and few-shot (same model, same rows):

| Model | Metric | fail -> pass | pass -> fail |
|---|---|---|---|
| groq/gpt-oss-20b | correctness_rate | 5 | 1 |
| groq/gpt-oss-20b | faithfulness_rate | 5 | 2 |
| groq/gpt-oss-20b | refusal_rate | 4 | 0 |
| groq/gpt-oss-20b | fidelity_pass_rate | 1 | 0 |
| groq/gpt-oss-120b | correctness_rate | 0 | 2 |
| groq/gpt-oss-120b | faithfulness_rate | 4 | 5 |
| groq/gpt-oss-120b | refusal_rate | 4 | 0 |
| groq/gpt-oss-120b | fidelity_pass_rate | 0 | 0 |
| groq/qwen-27b | correctness_rate | 0 | 0 |
| groq/qwen-27b | faithfulness_rate | 5 | 7 |
| groq/qwen-27b | refusal_rate | 3 | 0 |
| groq/qwen-27b | fidelity_pass_rate | 0 | 3 |
