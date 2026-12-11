Weakest metric of the first run: **refusal_rate** (mean over models 0.02). Improvement tried: the `refusal` prompt rule (zero-shot).

| Model | refusal_rate before | refusal_rate after |
|---|---|---|
| groq/gpt-oss-20b | 0.00 | 1.00 |
| groq/gpt-oss-120b | 0.05 | 1.00 |
| groq/qwen-27b | 0.00 | 1.00 |

All metrics, before and after:

| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.24 | 0.59 | 0.00 | 0.33 | 0.00 | 1.27 | 581.19 | 286.69 | 0.00 |
| groq/gpt-oss-120b | zero_shot | 0.38 | 0.78 | 0.05 | 0.67 | 0.02 | 1.10 | 581.19 | 255.44 | 0.00 |
| groq/qwen-27b | zero_shot | 0.14 | 0.93 | 0.00 | 0.00 | 0.02 | 0.83 | 559.52 | 71.00 | 0.00 |
| groq/gpt-oss-20b | zero_shot + refusal rule | 0.29 | 0.70 | 1.00 | 0.17 | 0.00 | 0.85 | 615.31 | 298.60 | 0.00 |
| groq/gpt-oss-120b | zero_shot + refusal rule | 0.33 | 0.85 | 1.00 | 0.67 | 0.02 | 1.10 | 615.31 | 249.19 | 0.00 |
| groq/qwen-27b | zero_shot + refusal rule | 0.14 | 0.93 | 1.00 | 0.00 | 0.00 | 0.72 | 595.40 | 58.69 | 0.00 |
