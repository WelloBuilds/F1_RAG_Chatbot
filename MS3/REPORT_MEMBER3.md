# Report section - LLM layer (Member 3)
> Draft written to match milestone section 6. Text in **<<FILL>>** must come from YOUR real run (`results/report_tables.md` has every table ready to paste). Do not paste dry-run / fixture numbers.

## 1. Role of the language model in the architecture
Retrieval is symbolic and deterministic: the classifier picks an intent, entity extraction fills the parameters, and a parameterised Cypher template returns rows from the Milestone 2 graph. The prediction path is statistical: the saved Milestone 1 model scores one feature row and SHAP is computed live. The language model sits **after** both: it receives only their output and turns it into sentences. It never writes Cypher, never sees an empty result (empty results are answered by a fixed message: "The knowledge graph has no data for that question."), and out-of-domain questions are refused by a fixed message without any model call. If a call fails the user sees only "API connection error" and the answer falls back to a direct reading of the retrieved rows (or of the SHAP contributions), so the facts are never lost.

## 2. Prompt design (`llm_layer/prompts.py`)
Three parts, as required.
* **Persona** (system message): an F1 data analyst who answers only from the knowledge graph and has no memory of real races. Chosen to make "I do not know" a natural behaviour.
* **Context** (user message): the question, the detected intent, the extracted entities, the retrieved rows (numbered, `column=value`, at most 15), the scope sentence of the template ("Grand Prix results only, sprints excluded"), and a short column glossary.
* **Task**: use only the context; quote numbers and names exactly; do not calculate or add anything; at most four sentences; finish with the scope of the figures; say the context is insufficient when it is; no causal wording. The explanation prompt adds: say which features pushed the probability up or down and by roughly how much; never present a contribution as a cause; do not guess the actual finish; use graph facts only if listed (they are restricted to races strictly before the scored race).
* **Few-shot variant**: the same rules plus worked examples with invented names (so a copied name is detectable as unfaithful): a normal answer, a ranking, and a refusal.
* Temperature 0 for every model so comparisons are repeatable.

## 3. Models compared
**<<FILL: final list>>** Default list in `models.json`: GPT-OSS 20B and GPT-OSS 120B (same family, two sizes) and Qwen 3.8 27B (a different family), all through Groq; Qwen 2.5 7B through a local Ollama server is optional. (Llama 3.1 8B / 3.3 70B were planned first, but Groq now offers them to Enterprise plans only: the API answered 'model not found'.) Same prompts, same retrieved rows, same scoring for all.

## 4. Metrics (`llm_layer/metrics.py`) - definitions and honest limits
| Metric | Definition | Limit |
|---|---|---|
| Answer correctness | Names and numbers of the first 3 retrieved rows (the gold facts are the template's own output, never hand-typed) all appear in the answer. Integers exact, decimals to 2 places, percentages accepted. | A summarising answer on list-valued columns can be marked wrong. |
| Faithfulness | No number and no capitalised name in the answer that is absent from the context (question, entities, rows, scope, glossary). | Regex heuristic: an unknown sentence-opening capitalised word is flagged; numbers written in words above twenty are not read. |
| Out-of-scope refusal | For empty-result and out-of-scope items: the answer contains a recognised "I do not have the knowledge / insufficient / no data" phrase and invents nothing. | Phrase list based. |
| Explanation fidelity | Passes only if the explanation names all top-3 SHAP features, names no feature outside the listed contributions, and states the right direction for each. | Direction read from keywords. |
| Causal-language flag | Keyword hint (because, caused, due to...) plus the human flag in the sheet. | Hint only. |
| Latency, tokens | Mean per call; token counts come from the provider when given, otherwise estimated (about 4 characters per token; flagged in the records). | Free-tier latency varies with load. |

## 5. LLM comparison
**<<FILL: paste `compare_summary.md`>>** then 3-5 sentences: which model is best on correctness / faithfulness / refusal / fidelity, the latency and token cost, which one you chose for the app and why.

## 6. Zero-shot vs few-shot
**<<FILL: paste `shots_summary.md` and `shots_flips.md`>>** The flips table counts, per model and metric, how many items went from fail to pass and from pass to fail when the worked examples were added. **<<FILL: 2-3 sentences of interpretation, e.g. did few-shot help the small model more than the large one?>>**

## 7. Before-and-after improvement
**<<FILL: paste `before_after.md`>>** The script picks the weakest metric of the first run (mean over models) and applies the matching prompt rule: correctness -> "put the direct answer first with exact names and numbers"; faithfulness -> "check silently that every name and number is in the context"; refusal -> "reply exactly with the refusal sentence"; fidelity -> "name the strongest positive, the strongest negative, then every listed feature with its direction". **<<FILL: before and after numbers for the metric, and what changed in the answers>>**

## 8. Qualitative sheet
40 items = 4 questions for each of the 10 intents (including out-of-scope and podium prediction), every compared model's answer, two raters, fluency 1-5 and a causal-language flag, filled by hand in `results/qualitative_sheet.csv`. **<<FILL: paste `qualitative_scores.md` (means, agreement, quadratic kappa) and one example of a causal-language answer>>**

## 9. Error analysis (LLM-side stages)
**<<FILL: paste `error_analysis.md` table and 3-4 examples from it>>** Stages: API error, model misread the rows, hallucination (a number or name not in the context), no refusal, explanation fidelity, causal language. Intent and entity errors are analysed by Member 1 and wrong or empty rows by Member 2.

## 10. Improvements and issues met (examples you can use)
Check each one in your own repository history before citing it as yours.
* **Metric false alarms on column names.** The first faithfulness check flagged "Avg Finish" as an invented name because the vocabulary treated the column `Avg_Finish` as one word. Fix: split names on underscores. Effect on the mock test set: a model that is faithful by construction went from 0.89 to 1.00 faithfulness.
* **Generic words matched too much.** A team called "Haas F1 Team" counted as found in any answer containing "team", and "British Grand Prix" in any answer containing "Grand Prix". Fix: ignore generic words and match the distinctive word.
* **Free-tier limits.** Rate-limit errors and daily token limits interrupted long runs. Fix: retries that honour the provider's wait time, a pause between calls, and a cache that saves every good answer immediately so the same command resumes where it stopped.
* **Models without a system role.** Some free models reject a system message; the prompt is merged into a single user message for them (`supports_system_role`).

## 11. Remaining limitations
* Faithfulness, refusal and fidelity are heuristics; they can be wrong in both directions, so every flag is stored per answer for manual checking and the qualitative sheet is the human check.
* Few items per intent (4) and only 5 explanation cases: differences between models can be noise. **<<FILL: say so next to your numbers>>**
* Free-tier model names and limits change; results are for the date of the run **<<FILL: date and model versions>>**.
* The model can still write awkward or slightly causal wording; the prompt reduces it but cannot guarantee it.
* Follow-up resolution, clarification and Cypher correctness are outside this layer (Members 1, 2, 4).
