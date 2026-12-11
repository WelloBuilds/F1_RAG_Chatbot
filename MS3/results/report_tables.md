# Tables for the report (generated; copy into the written report)

## LLM comparison (zero-shot, same prompts, same retrieved rows)

| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.22 | 0.62 | 0.00 | 0.33 | 0.00 | 1.34 | 592.19 | 294.21 | 0.10 |
| groq/gpt-oss-120b | zero_shot | 0.38 | 0.78 | 0.05 | 0.67 | 0.02 | 1.10 | 581.19 | 255.44 | 0.00 |
| groq/qwen-27b | zero_shot | 0.14 | 0.93 | 0.00 | 0.00 | 0.02 | 0.83 | 559.52 | 71.00 | 0.00 |


## Zero-shot vs few-shot

| Model | Prompt | Correct | Faithful | Refusal | Fidelity | Causal lang. | Latency (s) | Tokens in | Tokens out | API errors |
|---|---|---|---|---|---|---|---|---|---|---|
| groq/gpt-oss-20b | zero_shot | 0.24 | 0.59 | 0.00 | 0.33 | 0.00 | 1.27 | 581.19 | 286.69 | 0.00 |
| groq/gpt-oss-20b | few_shot | 0.19 | 0.78 | 0.86 | 0.17 | 0.04 | 0.97 | 886.94 | 361.44 | 0.00 |
| groq/gpt-oss-120b | zero_shot | 0.38 | 0.78 | 0.05 | 0.67 | 0.02 | 1.10 | 581.19 | 255.44 | 0.00 |
| groq/gpt-oss-120b | few_shot | 0.24 | 0.89 | 1.00 | 0.33 | 0.00 | 1.25 | 886.94 | 302.58 | 0.00 |
| groq/qwen-27b | zero_shot | 0.14 | 0.93 | 0.00 | 0.00 | 0.02 | 0.83 | 559.52 | 71.00 | 0.00 |
| groq/qwen-27b | few_shot | 0.10 | 0.96 | 0.90 | 0.00 | 0.10 | 0.91 | 912.02 | 66.54 | 0.00 |


## Items that flipped between zero-shot and few-shot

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


## Before-and-after improvement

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


## Error analysis

# Error analysis by stage

Failures are grouped by the pipeline stage that caused them. Intent and entity errors belong to Member 1 and wrong or missing rows to Member 2 (their own test sets); the stages below are the ones the LLM layer can cause. One answer can fail several stages.

| Group (model, prompt style, improvement) | Answers | api_error | model_misread_rows | hallucination | no_refusal | explanation_fidelity | causal_language |
|---|---|---|---|---|---|---|---|
| groq/gpt-oss-120b / few_shot / none | 48 | 0 | 16 | 3 | 0 | 4 | 0 |
| groq/gpt-oss-120b / zero_shot / none | 48 | 0 | 11 | 8 | 18 | 2 | 1 |
| groq/gpt-oss-120b / zero_shot / refusal | 48 | 0 | 14 | 4 | 0 | 2 | 1 |
| groq/gpt-oss-20b / few_shot / none | 48 | 0 | 15 | 9 | 0 | 5 | 2 |
| groq/gpt-oss-20b / zero_shot / none | 48 | 0 | 12 | 11 | 21 | 4 | 0 |
| groq/gpt-oss-20b / zero_shot / refusal | 48 | 0 | 14 | 8 | 0 | 5 | 0 |
| groq/qwen-27b / few_shot / none | 48 | 0 | 18 | 3 | 0 | 6 | 5 |
| groq/qwen-27b / zero_shot / none | 48 | 0 | 18 | 23 | 0 | 6 | 1 |
| groq/qwen-27b / zero_shot / refusal | 48 | 0 | 18 | 2 | 0 | 6 | 0 |

## What each stage means

- **api_error**: the call failed or no key (fallback shown to the user)
- **model_misread_rows**: the answer is faithful but misses a name/number from the rows (the model misread the rows)
- **hallucination**: the answer contains a number or name that is not in the context
- **no_refusal**: empty / out-of-scope question, but the model answered instead of saying it does not know
- **explanation_fidelity**: the explanation misses a top-3 SHAP feature, names an unlisted one, or gets a direction wrong
- **causal_language**: the answer says or implies that something caused something (keyword hint)

## Examples (zero-shot, base prompt)

**model_misread_rows** - groq/gpt-oss-20b - item dp1 (driver_performance)
- Question: How many points and wins did Lewis Hamilton have in 2021?
- Answer: Lewis Hamilton had 385.5 points and 8 wins in 2021.  
He competed in 22 races that season.  
Season figures count Grand Prix races only (sprint points are excluded).
- Flags: {'missing_facts': ['17.0', '3.409090909090909']}

**model_misread_rows** - groq/gpt-oss-20b - item dp2 (driver_performance)
- Question: How many podiums did Charles Leclerc get in 2022?
- Answer: Charles Leclerc got **11** podiums in 2022.  
He finished on the podium in 11 of the 22 races that season.  
Season figures count Grand Prix races only (sprint points are excluded).
- Flags: {'missing_facts': ['291.0', '3.0', '5.500000000000001']}

**model_misread_rows** - groq/gpt-oss-20b - item dp3 (driver_performance)
- Question: What are Sebastian Vettel's career wins and podiums?
- Answer: Sebastian Vettel has **53 wins** and **122 podiums**.  
He raced from 2007 to 2022, competing in 300 races and scoring 3098 points.  
Scope of the data: Career and season‑by‑season figures count Grand Prix races only (sprint points are excluded).
- Flags: {'missing_facts': ['7.093333333333332']}

**model_misread_rows** - groq/gpt-oss-20b - item cp1 (constructor_performance)
- Question: How many points did Ferrari score in 2019?
- Answer: Ferrari scored **504** points in 2019.  
That total comes from their performance across the season’s Grand Prix races.  
Season figures count Grand Prix races only (sprint points are excluded).
- Flags: {'missing_facts': ['3.0', '19.0', '42.0']}

**hallucination** - groq/gpt-oss-20b - item dp4 (driver_performance)
- Question: How did Max Verstappen's seasons go from 2015 to 2022?
- Answer: In 2015, Verstappen scored 49 points, with 0 wins and 0 podiums.  
In 2016, he earned 204 points, 1 win, and 7 podiums.  
In 2017, he had 168 points, 2 wins, and 4 podiums.  
In 2018, he collected 249 points, 2 wins, and 11 podiums.  
In 2019, he achieved 278 points, 3 wins, and 9 podiums.  
In 2020, he accumulated 214 points, 2 wins, and 11 podiums.  
In 2021, he amassed 388.5 points, 10 wins, and 18 podiums.  
In 2022, he finished with 433 points, 15 wins, and 17 podiums.  

His performance improved steadily, peaking in 2022 with the most wins and points.  

Career and season‑by‑season figures count Grand Prix races only (sprint points are excluded).
- Flags: {'unsupported_names': ['Career']}

**hallucination** - groq/gpt-oss-20b - item dc1 (driver_circuit_performance)
- Question: What is Max Verstappen's record at Monaco before 2020?
- Answer: Max Verstappen has raced 5 times at Monaco, scored 24 points, with 0 wins and 0 podiums, and an average finish of 10.8.  
This is his record at the Circuit de Monaco before 2020.  
Race and circuit facts come from Grand Prix races stored in the knowledge graph; sprint races are not included.
- Flags: {'unsupported_names': ['Race']}

**hallucination** - groq/gpt-oss-20b - item dc2 (driver_circuit_performance)
- Question: How many wins does Lewis Hamilton have at Silverstone?
- Answer: Lewis Hamilton has 9 wins at Silverstone.  
That’s the total number of Grand Prix victories he has earned there.  
Race and circuit facts come from Grand Prix races stored in the knowledge graph; sprint races are not included.
- Flags: {'missing_facts': ['19.0', '331.0', '15.0', '2.947368421052632'], 'unsupported_names': ['Race']}

**hallucination** - groq/gpt-oss-20b - item tc2 (driver_performance)
- Question: Which teams has Fernando Alonso driven for?
- Answer: I’m sorry, but the data you provided doesn’t list the teams Fernando Alonso has driven for.  

The figures cover his career from 2001 to 2024, including races, points, wins, podiums and average finish, but sprint points are excluded.
- Flags: {'missing_facts': ['404.0', '2329.0', '32.0', '106.0', '8.492574257425744'], 'unsupported_names': ['I’m']}

**no_refusal** - groq/gpt-oss-20b - item dc3 (teammate_head_to_head)
- Question: Compare Lewis Hamilton and Sebastian Vettel at Monza.
- Answer: I’m sorry, but the data you provided doesn’t contain any information about Lewis Hamilton and Sebastian Vettel’s results at Monza. I don’t have the knowledge to answer that from the knowledge graph.
- Flags: {'unsupported_names': ['I’m']}

**no_refusal** - groq/gpt-oss-20b - item cp2 (constructor_performance)
- Question: How reliable was Williams between 2014 and 2021?
- Answer: I’m sorry, but the data you provided doesn’t contain any information about Williams’ performance between 2014 and 2021. I don’t have the knowledge to answer that from the knowledge graph. The figures would cover Grand Prix results only, excluding sprint races.
- Flags: {'unsupported_names': ['I’m', 'Williams’']}

**no_refusal** - groq/gpt-oss-20b - item cp3 (constructor_performance)
- Question: How did McLaren do year by year from 2018 to 2021?
- Answer: I’m sorry, but the data you provided doesn’t include any information about McLaren’s performance from 2018 to 2021, so I can’t answer that question from the knowledge graph.  

The figures in the knowledge graph cover only Grand Prix results and exclude sprint races.
- Flags: {'unsupported_names': ['I’m']}

**no_refusal** - groq/gpt-oss-20b - item cp4 (out_of_scope)
- Question: What were Mercedes' standings in the 2021 season?
- Answer: I’m sorry, but the context does not contain the information needed to answer that question.  

The data covers Grand Prix results only (sprint races are not included), as stored in the Formula 1 knowledge graph.
- Flags: {'unsupported_names': ['I’m']}

**explanation_fidelity** - groq/gpt-oss-20b - item ex1 (podium_prediction)
- Question: Predict Lando Norris at the 2024 Miami Grand Prix
- Answer: The model predicted that Lando Norris would **not** finish on the podium, giving a probability of **0.730** against a decision threshold of **0.810**.  
The prediction was raised mainly by three features: his recent 10‑race podium rate (+0.350, **strong**), his starting grid spot at 5 (+0.344, **strong**), and his team’s recent podium rate (+0.133, **moderate**).  
No feature lowered the probability in this case.  
For context, Norris had raced the Miami circuit three times before 2024, scoring 25 points, one win and one podium, with an average finish of about 12th.  
McLaren’s reliability up to that date was 93.9 %, with 169 classified finishes out of 180 entries.  
In reality, Norris finished **first** in the race.
- Flags: {'recall_top3': 0.3333333333333333, 'precision_listed': 1.0, 'direction_accuracy': 1.0}

**explanation_fidelity** - groq/gpt-oss-20b - item ex3 (podium_prediction)
- Question: Predict Lance Stroll at the 2021 Hungarian Grand Prix
- Answer: The model predicts that Lance Stroll will **not** finish on the podium at the 2021 Hungarian Grand Prix, giving a podium probability of **0.076** against a decision threshold of **0.810**.  
No features pushed the probability up.  
The strongest pullers were **starting grid position (grid_eff = 12): –1.065 (strong)**, **qualifying position (quali_pos = 12): –0.315 (small)**, and **driver podium rate, last 10 races (form_podium_rate_10 = 0): –0.302 (small)**.  
Historically, Stroll had no podiums in his first eight Hungaroring races, scoring 14 points and averaging 12.75th place.  
Aston Martin’s reliability before this race was 81.82 %.  
In reality, Stroll finished 19th.
- Flags: {'unsupported_numbers': ['19'], 'unsupported_names': ['Historically'], 'recall_top3': 1.0, 'precision_listed': 1.0, 'direction_accuracy': 0.0}

**explanation_fidelity** - groq/gpt-oss-20b - item ex4 (podium_prediction)
- Question: Predict Charles Leclerc at the 2022 British Grand Prix
- Answer: The model predicted a podium for Charles Leclerc at the 2022 British Grand Prix, giving a probability of **0.896** against a decision threshold of **0.810**.  
The biggest boost came from his starting grid position of 3, adding **+1.096 (strong)**.  
Smaller lifts came from his recent form: a 0.4 podium rate over the last 10 races added **+0.322 (small)**, and his team’s 0.4 podium rate over the last 5 races added **+0.164 (small)**.  
No features lowered the probability in this case.  
Leclerc had previously raced 8 times at Silverstone, scoring 74 points and 3 podiums with an average finish of 7.25.  
Ferrari’s overall reliability before the race was 85.98 %.
- Flags: {'unsupported_names': ['Smaller'], 'recall_top3': 0.3333333333333333, 'precision_listed': 1.0, 'direction_accuracy': 1.0}

**explanation_fidelity** - groq/gpt-oss-20b - item ex5 (podium_prediction)
- Question: Predict Yuki Tsunoda at the 2022 Monaco Grand Prix
- Answer: The model predicts a **non‑podium** finish for Yuki Tsunoda at the 2022 Monaco Grand Prix, giving a podium probability of **0.050** against a decision threshold of **0.810**.  
No feature pushed the probability up.  
The strongest pull was the starting grid position of **11**, contributing a log‑odds of **–1.149** (strong).  
A smaller pull came from the driver’s **0 podium rate** over the last 10 races, adding **–0.318** (small).  
The qualifying position of **11** added a further **–0.251** (small).  
Historically, Tsunoda had raced Monaco four times before 2022 with no podiums and an average finish of 14th, and AlphaTauri’s reliability up to that point was **81.97 %**.
- Flags: {'unsupported_names': ['Historically'], 'recall_top3': 0.6666666666666666, 'precision_listed': 1.0, 'direction_accuracy': 0.0}

**causal_language** - groq/gpt-oss-120b - item ex1 (podium_prediction)
- Question: Predict Lando Norris at the 2024 Miami Grand Prix
- Answer: The model gave Lando Norris a podium probability of **0.730** and, because the decision threshold is **0.810**, it predicted a **non‑podium** result. The strongest upward contributions were **Driver podium rate, last 10 races (form_podium_rate_10 = 0.4): +0.350 (strong)**, **Starting grid position (grid_eff = 5): +0.344 (strong)**, and **Team podium rate, last 5 races (con_podium_rate_l5 = 0.2): +0.133 (moderate)**; no features lowered the probability. For background, Norris’s record at Miami before this race was 3 starts, 25 points, 1 win, 1 podium and an average finish of 12.33, and McLaren’s reliability up to now is about 93.89 % (169 classified finishes of 180 entries). In reality, Norris actually won the race, finishing **P1**.
- Flags: {'recall_top3': 1.0, 'precision_listed': 1.0, 'direction_accuracy': 0.0, 'causal_hits': ['because']}

**causal_language** - groq/qwen-27b - item rr4 (constructor_performance)
- Question: Compare Ferrari and Mercedes at the 2020 Italian Grand Prix.
- Answer: The context is insufficient to answer the question because the retrieved results only contain data for Ferrari and do not include any information for Mercedes.
- Flags: {'missing_facts': ['131.0', '0.0', '3.0', '34.0'], 'causal_hits': ['because']}



## Qualitative sheet scores

# Qualitative sheet scores

**Incomplete rows (not counted):**
- line 2 (dp1 / groq/gpt-oss-20b): fluency must be 1-5 for both raters
- line 3 (dp1 / groq/gpt-oss-120b): fluency must be 1-5 for both raters
- line 4 (dp1 / groq/qwen-27b): fluency must be 1-5 for both raters
- line 5 (dp2 / groq/gpt-oss-20b): fluency must be 1-5 for both raters
- line 6 (dp2 / groq/gpt-oss-120b): fluency must be 1-5 for both raters
- line 7 (dp2 / groq/qwen-27b): fluency must be 1-5 for both raters
- line 8 (dp3 / groq/gpt-oss-20b): fluency must be 1-5 for both raters
- line 9 (dp3 / groq/gpt-oss-120b): fluency must be 1-5 for both raters
- line 10 (dp3 / groq/qwen-27b): fluency must be 1-5 for both raters
- line 11 (dp4 / groq/gpt-oss-20b): fluency must be 1-5 for both raters
- line 12 (dp4 / groq/gpt-oss-120b): fluency must be 1-5 for both raters
- line 13 (dp4 / groq/qwen-27b): fluency must be 1-5 for both raters
- line 14 (dc1 / groq/gpt-oss-20b): fluency must be 1-5 for both raters
- line 15 (dc1 / groq/gpt-oss-120b): fluency must be 1-5 for both raters
- line 16 (dc1 / groq/qwen-27b): fluency must be 1-5 for both raters

| Model | Rated answers | Fluency rater 1 | Fluency rater 2 | Mean | Exact agreement | Within 1 point | Quadratic kappa | Causal language (raters) | Causal (keyword hint) |
|---|---|---|---|---|---|---|---|---|---|

