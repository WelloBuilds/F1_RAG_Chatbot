# Study guide - Member 3 (LLM layer). Read this before the evaluation.

## 1. The whole project as a story
Imagine a **library of Formula 1 facts** (the Neo4j knowledge graph, Milestone 2) and a **fortune-teller machine** (the podium model, Milestone 1).
* **Member 1** is the *receptionist*: reads your question, decides what kind of question it is (intent) and which names are in it (entities).
* **Member 2** is the *librarian*: takes the intent + names, runs a fixed, safe search (a Cypher template) and brings back **rows of facts**. She also runs the fortune-teller and its explanation chart (SHAP).
* **Member 3 (you)** is the *storyteller*: you get the question and the facts the librarian found, and you say them in a friendly sentence. **You are only allowed to read the card you were given.** If the card is empty you say "I don't know". You may never use your own memory about F1.
* **Member 4** is the *builder of the shop*: the screen (Streamlit), the memory of the conversation (cache), the log book, and the wires between everyone.

Why the storyteller is limited: language models *invent* things when they are not sure (hallucination). The graph holds true facts, so we let the graph provide the facts and the model only provides the words. That is the whole idea of **Graph-RAG** (Retrieval-Augmented Generation): retrieve first, then generate from what was retrieved.

## 2. Your 8 jobs, simply
1. **The prompt** (`prompts.py`) - the instruction paper you hand the model. Three parts: *Persona* (who you are: a careful F1 analyst), *Context* (question, intent, names, rows, scope, column meanings), *Task* (rules: use only the context, quote numbers exactly, add nothing, say the scope, say "insufficient" if empty, no "caused"). A second prompt does the same for **prediction explanations** (probability, threshold, SHAP up/down features, graph facts).
2. **Calling the models** (`providers.py`, `config.py`, `models.json`) - talk to free models (Groq). Three models of different family/size (GPT-OSS 20B, GPT-OSS 120B, Qwen 3.8 27B) get the *same* prompt and the *same* rows, so the comparison is fair. Temperature 0 = no randomness. The key lives in `.env` (never in git).
3. **Safety nets** (`fallback.py`, `service.py`) - empty rows: fixed message, model not even called. Call fails: the user sees only "API connection error" and still gets the facts as plain text. Out-of-domain: fixed refusal, no retrieval trace.
4. **Logging** (`logging_utils.py`) - one line per turn: question, intent, entities, template, Cypher, rows, prompt, answer, model, latency, tokens.
5. **Measuring** (`metrics.py`, `textmatch.py`, `runner.py`) - how good is each model? Correctness, faithfulness, refusal, explanation fidelity, causal language, latency, tokens.
6. **Experiments** (`run_eval.py`): *compare* models; *shots*: zero-shot vs few-shot; *improve*: weakest metric -> add one rule -> rerun -> before/after.
7. **Human check** (`sheet`, `sheetscore`): 40 answers, two people give fluency 1-5 and flag "caused" wording.
8. **Report** (`errors`, `report`, `REPORT_MEMBER3.md`): tables, error analysis by stage, improvements, limitations.

## 3. Words you must be able to explain
* **Grounding**: the answer is tied to retrieved facts. **Hallucination**: the model says something not in the facts.
* **Zero-shot**: just rules. **Few-shot**: rules + a few solved examples (we use invented names so a copied name is detectable).
* **System / user message**: the system message is the persona; some free models don't accept it, so we merge it into the user message (`supports_system_role`).
* **Temperature 0**: always the most likely word, so reruns give (nearly) the same answer: needed for a fair comparison.
* **Tokens**: pieces of words the model reads/writes; cost and speed depend on them. **Latency**: seconds per call.
* **Fallback**: what the user sees when the model can't answer. **Cache**: we save every good answer so a stopped run resumes.
* **Mock models**: fake models only for testing the code. Their numbers are never reported.
* **SHAP contribution**: how much a feature pushed this one prediction up (+) or down (-). It shows what the *model relies on*, **not what causes** a podium.

## 4. How one question flows (everyone must be able to say this)
"How many wins did Hamilton have at Silverstone before 2020?" -> (1) classifier: intent *driver_performance*; extractor: driver=Hamilton, circuit=Silverstone, before 2020 -> (2) template runs Cypher with those as **parameters** (never pasted text) -> rows -> (3) `service.answer`: no rows? fixed message. Otherwise build the prompt (Persona/Context/Task) -> send to the chosen model(s) -> (4) answer shown next to the retrieval trace (intent, entities, Cypher, rows); if the call failed: "API connection error" + facts as plain text -> (5) the turn is logged; the entity cache keeps Hamilton for "And in 2020?".
Prediction path: form/chat -> Milestone 1 model gives probability -> SHAP computed live -> `service.explain` builds the explanation prompt (features, up/down contributions, global findings, graph facts **before** that race) -> explanation text next to the SHAP plot.

## 5. The metrics: what, why, how, limits
| Metric | Question it answers | How it is computed |
|---|---|---|
| Correctness | Did it say the right facts? | Names/numbers of the first 3 rows (gold = what the template returned, never hand-typed) must appear in the answer. |
| Faithfulness | Did it add anything not given? | Every number and Capitalised name in the answer must be in the context. |
| Refusal | On empty/out-of-scope, did it say "I don't know" without inventing? | Looks for refusal phrases + no invented facts. |
| Explanation fidelity | Does the explanation match SHAP? | Names all top-3 features, none outside the listed ones, correct up/down. |
| Causal language | Did it say "because/caused"? | Keyword hint + human flag. |
| Latency / tokens | How fast / how big? | Measured per call (tokens estimated if the provider doesn't report). |
All are **heuristics** (rules on text), not a perfect judge: say this proudly, it's honest, and the qualitative sheet is the human check.

## 5b. Member 2's real intents (so you can name them)
driver_performance, driver_circuit_performance, constructor_performance, teammate_head_to_head, race_results, qualifying_performance, pit_stop_analysis, team_changes (8 graph intents, 18 Cypher templates in `queries.py`), plus `podium_prediction` and `out_of_scope` = 10 intents.

## 6. Likely questions and short answers
1. *What does your part do?* Turns retrieved rows / SHAP output into a sentence, only from that context; compares models and prompts; measures quality.
2. *Why not let the LLM write Cypher or answer directly?* It would hallucinate and could produce unsafe/incorrect queries; templates are deterministic and testable.
3. *What stops hallucination?* Prompt rules, temperature 0, empty-results short-circuit, scope sentence, and the faithfulness metric that catches leaks.
4. *What if there are no rows?* The model is not called; the app says the knowledge graph has no data.
5. *What if the API fails?* Only "API connection error" is shown; the answer falls back to a direct reading of the rows.
6. *Where is the API key?* `.env` (git-ignored) or an environment variable; never in code or in `.env.example`.
7. *Why these 3 models?* Different family and size (GPT-OSS 20B vs 120B vs Qwen 27B), through Groq; same prompt and rows for all.
8. *Zero-shot vs few-shot?* Same model, same rows, with/without worked examples; we report the metric difference and how many items flipped.
9. *Before-and-after?* The weakest metric of the first run gets one targeted prompt rule; rerun; both numbers reported.
10. *How do you know an answer is correct?* Gold facts come from the template's own rows at evaluation time.
11. *How do you detect an invented name/number?* Compare each number/capitalised word with the context text; unknown ones are flagged.
12. *Limits of that check?* Unusual capitalised words or numbers in words can be wrong; hence manual qualitative review.
13. *How is the explanation kept non-causal?* The task says contributions show what the model relies on; the causal keyword check and human flag test it.
14. *What do SHAP + graph facts add?* SHAP: why the model gave this probability; graph facts: past results before the race (strictly earlier dates, no leakage).
15. *Why only races before the scored date?* Using that race or later would be data leakage.
16. *Why temperature 0?* Repeatable, fair comparison.
17. *What are tokens/latency for?* Cost and speed comparison between models.
18. *Why a cache of answers?* Free tiers have limits; a stopped run resumes, nothing is paid twice.
19. *What is the mock model for?* Testing the pipeline offline; we never report its numbers.
20. *Hardest problem you solved?* Examples: faithfulness check flagged column names like Avg_Finish (fixed by splitting on underscores); free-tier rate limits (retries + cache); models without system role (merge).
21. *What would you improve?* More items per intent, an LLM-judge or more careful parsing for faithfulness, better few-shot examples chosen per intent.
22. *Which model did you choose for the app and why?* **Answer from your real results table** (best faithfulness/correctness for acceptable latency).
23. *Show me the log / the prompt for a turn.* `logs/turns.jsonl`; prompt is stored in full.
24. *What if two models disagree?* The chat shows both side by side, each labelled with its id; the rows (trace) are the ground truth.
25. *What can't it do?* Follow-ups/clarifications (Members 1, 4), wrong rows (Member 2), facts outside the graph.

## 7. Demo checklist for the evaluation day
`python -m evaluation.run_eval ping` works; the app shows two models side by side; unplug the key (or set a wrong one) and show "API connection error" + facts; ask an out-of-scope question; show a prompt in the log; open `results/report_tables.md`.
