Weakest metric of the rescored first run: **refusal_rate** (mean over models 0.42). Existing improvement run: the `refusal` prompt rule (zero-shot).

| Model | refusal_rate before | refusal_rate after |
|---|---|---|
| groq/gpt-oss-20b | 0.00 | 1.00 |
| groq/gpt-oss-120b | 0.25 | 1.00 |
| groq/qwen-27b | 1.00 | 1.00 |

All metrics, before and after:

| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.97 | 1.00 | 0.00 | 0.60 | 0.00 | 0.67 | 603.90 | 354.95 | 0.00 |
| groq/gpt-oss-120b | zero_shot | 1.00 | 0.97 | 0.25 | 0.75 | 0.03 | 1.02 | 622.13 | 257.72 | 0.05 |
| groq/qwen-27b | zero_shot | 0.97 | 1.00 | 1.00 | 1.00 | 0.02 | 0.91 | 584.17 | 73.98 | 0.00 |
| groq/gpt-oss-20b | zero_shot + refusal rule | 1.00 | 1.00 | 1.00 | 0.80 | 0.02 | 0.74 | 638.15 | 380.32 | 0.00 |
| groq/gpt-oss-120b | zero_shot + refusal rule | 0.97 | 0.97 | 1.00 | 1.00 | 0.00 | 0.97 | 653.73 | 302.60 | 0.02 |
| groq/qwen-27b | zero_shot + refusal rule | 0.97 | 0.97 | 1.00 | 1.00 | 0.00 | 0.65 | 620.17 | 72.88 | 0.00 |
