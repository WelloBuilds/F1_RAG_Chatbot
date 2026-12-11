| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.24 | 0.59 | 0.00 | 0.33 | 0.00 | 1.27 | 581.19 | 286.69 | 0.00 |
| groq/gpt-oss-20b | few_shot | 0.19 | 0.78 | 0.86 | 0.17 | 0.04 | 0.97 | 886.94 | 361.44 | 0.00 |
| groq/gpt-oss-120b | zero_shot | 0.38 | 0.78 | 0.05 | 0.67 | 0.02 | 1.10 | 581.19 | 255.44 | 0.00 |
| groq/gpt-oss-120b | few_shot | 0.24 | 0.89 | 1.00 | 0.33 | 0.00 | 1.25 | 886.94 | 302.58 | 0.00 |
| groq/qwen-27b | zero_shot | 0.14 | 0.93 | 0.00 | 0.00 | 0.02 | 0.83 | 559.52 | 71.00 | 0.00 |
| groq/qwen-27b | few_shot | 0.10 | 0.96 | 0.90 | 0.00 | 0.10 | 0.91 | 912.02 | 66.54 | 0.00 |

Items that flipped between zero-shot and few-shot (same model, same rows):

| Model | Metric | fail -> pass | pass -> fail |
|---|---|---|---|
| groq/gpt-oss-20b | correctness_rate | 1 | 2 |
| groq/gpt-oss-20b | faithfulness_rate | 25 | 2 |
| groq/gpt-oss-20b | refusal_rate | 18 | 0 |
| groq/gpt-oss-20b | fidelity_pass_rate | 1 | 2 |
| groq/gpt-oss-120b | correctness_rate | 0 | 3 |
| groq/gpt-oss-120b | faithfulness_rate | 23 | 0 |
| groq/gpt-oss-120b | refusal_rate | 20 | 0 |
| groq/gpt-oss-120b | fidelity_pass_rate | 1 | 3 |
| groq/qwen-27b | correctness_rate | 0 | 1 |
| groq/qwen-27b | faithfulness_rate | 21 | 1 |
| groq/qwen-27b | refusal_rate | 19 | 0 |
| groq/qwen-27b | fidelity_pass_rate | 0 | 0 |
