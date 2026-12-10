| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.30 | 0.56 | 0.00 | 0.00 | 0.00 | 0.70 | 592.87 | 375.26 | 0.07 |
| groq/gpt-oss-20b | few_shot | 0.50 | 0.54 | 1.00 | 0.40 | 0.10 | 0.84 | 908.08 | 408.05 | 0.05 |
| groq/gpt-oss-120b | zero_shot | 0.50 | 0.84 | 0.00 | 0.80 | 0.02 | 0.94 | 603.90 | 279.24 | 0.00 |
| groq/gpt-oss-120b | few_shot | 0.44 | 0.70 | 1.00 | 0.80 | 0.02 | 1.19 | 910.05 | 324.59 | 0.00 |
| groq/qwen-27b | zero_shot | 0.34 | 0.76 | 0.25 | 1.00 | 0.02 | 0.76 | 584.17 | 74.32 | 0.00 |
| groq/qwen-27b | few_shot | 0.34 | 0.62 | 1.00 | 0.40 | 0.07 | 0.74 | 937.17 | 73.49 | 0.00 |
