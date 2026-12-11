"""One command line for every experiment of Member 3's written evaluation (milestone section 6).

  python -m evaluation.run_eval ping      # FIRST: one tiny question per model (key / model name / internet check)
  python -m evaluation.run_eval compare   # >= 3 models, same prompts, same retrieved rows        -> results/compare_*
  python -m evaluation.run_eval shots     # zero-shot vs few-shot, same models, same rows         -> results/shots_*
  python -m evaluation.run_eval improve   # weakest metric -> one prompt improvement -> rerun      -> results/before_after.md
  python -m evaluation.run_eval sheet     # qualitative sheet: 4 questions per intent, every model -> results/qualitative_sheet.csv
  python -m evaluation.run_eval errors    # error analysis by stage with examples                  -> results/error_analysis.md
  python -m evaluation.run_eval sheetscore # AFTER two raters filled the sheet: means + agreement   -> results/qualitative_scores.md
  python -m evaluation.run_eval coverage  # do Member 2's template/intent names have scope + column wording?
  python -m evaluation.run_eval report    # every table in one file for the report                  -> results/report_tables.md
  python -m evaluation.run_eval all       # coverage, compare, shots, improve, sheet, errors, report
Every successful answer is cached in results/cache.jsonl: if a free-tier limit stops a run, run the same command again and it continues.

Options: --items FILE (default: the invented dry-run fixture)  --models models.json  --model-ids a b c  --out-dir results  --dry-run
--dry-run uses models_mock.json (offline test doubles): it only proves the pipeline works, never quote its numbers.
Real run: put your keys in .env, build the items from Member 2's pipeline (see evaluation/items.py), then run `all`."""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from llm_layer.config import load_models                                    # noqa: E402
from llm_layer.logging_utils import TurnLogger                              # noqa: E402,F401
from llm_layer.service import LLMService                                    # noqa: E402

from evaluation.items import load_items                                     # noqa: E402
from evaluation.runner import (IMPROVEMENT_FOR, QUALITY_METRICS, build_bundle, evaluate_item, flip_counts, read_records,   # noqa: E402
                               summarize, summary_markdown, weakest_metric, write_records)
from evaluation import analysis                                              # noqa: E402

DEFAULT_ITEMS = ROOT / "evaluation" / "data" / "items_fixture.jsonl"
FLIP_KEYS = {"correctness_rate": "correct", "faithfulness_rate": "faithful", "refusal_rate": "refusal_ok", "fidelity_pass_rate": "fidelity_pass"}
RUBRIC = ("Fluency (1-5, each rater scores alone): 1 = hard to read or broken; 2 = understandable but awkward; 3 = acceptable; "
          "4 = natural with a small flaw; 5 = fluent, natural, as a fan would say it.\nCausal-language flag: mark YES if the answer says or implies that one "
          "thing caused / decided / explains a result (the 'auto' column is only a keyword hint, decide by reading).")


def setup(args):
    models_file = ROOT / ("models_mock.json" if args.dry_run else args.models)
    service = LLMService(models_file, dotenv=str(ROOT / ".env"))
    ids = args.model_ids or [m for m in service.model_ids() if not service.models[m].optional]
    unknown = [m for m in ids if m not in service.models]
    if unknown:
        sys.exit(f"unknown model ids {unknown}; available: {service.model_ids()}")
    env_file, example = ROOT / ".env", ROOT / ".env.example"
    if not env_file.is_file() and example.is_file() and any(line.split("=", 1)[1].strip() for line in example.read_text(encoding="utf-8").splitlines()
                                                           if "=" in line and not line.startswith("#")):
        print("WARNING: a key is written in .env.example, but only .env is read. Copy the line into a NEW file named .env, then EMPTY .env.example "
              "(.env.example is committed to git: a key there is public).")
    missing = sorted({service.models[m].api_key_env for m in ids if not service.models[m].key_present})
    if missing:
        print(f"WARNING: no API key for {', '.join(missing)} -> those calls will fail and be counted as API errors (set them in .env)")
    items = load_items(args.items)
    if any(i.fixture for i in items):
        print("NOTE: the items are the invented FIXTURE (fixture=true): good for testing, NOT for the report.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return service, ids, items, out


def run_cached(service, items, ids, out: Path, styles=("zero_shot",), improvements=(None,), fresh=False):
    """Like runner.run_matrix, but every SUCCESSFUL answer is saved at once in <out>/cache.jsonl and reused next time when the item and the
    prompt are unchanged. So a run that hit a rate limit / daily token limit / lost internet simply continues where it stopped
    (re-run the same command); failed calls are retried; changing a prompt or an item re-asks only what changed. --fresh ignores the cache."""
    cache_path = out / "cache.jsonl"
    cache = {}
    if cache_path.is_file() and not fresh:
        cache = {(r["item_id"], r["model"], r["style"], r["improvement"]): r for r in read_records(cache_path)}
    records, asked, reused = [], 0, 0
    with open(cache_path, "a", encoding="utf-8") as handle:
        for model in ids:
            for style in styles:
                for improvement in improvements:
                    for item in items:
                        key = (item.id, model, style, improvement or "none")
                        cached = cache.get(key)
                        if cached and cached["prompt"] == build_bundle(item, style, improvement).text:
                            records.append(cached)
                            reused += 1
                            continue
                        record = evaluate_item(service, item, model, style, improvement)
                        asked += 1
                        if asked % 10 == 0:
                            print(f"    ... {asked} model calls so far ({model})", flush=True)
                        records.append(record)
                        if record["api_ok"]:
                            handle.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                            handle.flush()
                    failed = sum(1 for r in records if not r["api_ok"] and r["model"] == model and r["style"] == style and r["improvement"] == (improvement or "none"))
                    print(f"  {model} | {style} | {improvement or 'base prompt'}: {len(items)} items, {failed} failed calls")
    print(f"  ({asked} model calls made, {reused} answers reused from {cache_path})")
    if any(not r["api_ok"] for r in records):
        print("  Some calls failed (limit / key / network). Fix the cause and run the SAME command again: only the failed ones are repeated.")
    return records


def save_summary(out: Path, name: str, summary):
    (out / f"{name}_summary.md").write_text(summary_markdown(summary) + "\n", encoding="utf-8")
    (out / f"{name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with open(out / f"{name}_summary.csv", "w", newline="", encoding="utf-8") as handle:
        rows = list(summary.values())
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def cmd_compare(args):
    service, ids, items, out = setup(args)
    records = run_cached(service, items, ids, out, styles=("zero_shot",), fresh=args.fresh)
    write_records(out / "compare_records.jsonl", records)
    summary = summarize(records)
    save_summary(out, "compare", summary)
    print("\n" + summary_markdown(summary))
    return records


def cmd_shots(args):
    service, ids, items, out = setup(args)
    records = run_cached(service, items, ids, out, styles=("zero_shot", "few_shot"), fresh=args.fresh)
    write_records(out / "shots_records.jsonl", records)
    summary = summarize(records)
    save_summary(out, "shots", summary)
    lines = [summary_markdown(summary), "", "Items that flipped between zero-shot and few-shot (same model, same rows):", "",
             "| Model | Metric | fail -> pass | pass -> fail |", "|---|---|---|---|"]
    for model in ids:
        for metric, key in FLIP_KEYS.items():
            better, worse = flip_counts(records, model, key)
            lines.append(f"| {model} | {metric} | {better} | {worse} |")
    (out / "shots_flips.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def cmd_improve(args):
    service, ids, items, out = setup(args)
    first = run_cached(service, items, ids, out, styles=("zero_shot",), fresh=args.fresh)
    summary1 = summarize(first)
    metric, means = weakest_metric(summary1, "zero_shot")
    if metric is None:
        sys.exit("no quality metric could be computed (all calls failed?) - nothing to improve")
    improvement = IMPROVEMENT_FOR[metric]
    print(f"weakest metric on the first run: {metric} (means {means}) -> applying the '{improvement}' prompt rule")
    second = run_cached(service, items, ids, out, styles=("zero_shot",), improvements=(improvement,), fresh=args.fresh)
    summary2 = summarize(second)
    write_records(out / "improve_records.jsonl", first + second)
    lines = [f"Weakest metric of the first run: **{metric}** (mean over models {means[metric]:.2f}). Improvement tried: the `{improvement}` prompt rule (zero-shot).", "",
             f"| Model | {metric} before | {metric} after |", "|---|---|---|"]
    for model in ids:
        before = next((s[metric] for s in summary1.values() if s["model"] == model), None)
        after = next((s[metric] for s in summary2.values() if s["model"] == model), None)
        fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
        lines.append(f"| {model} | {fmt(before)} | {fmt(after)} |")
    lines += ["", "All metrics, before and after:", "", summary_markdown({**summary1, **summary2})]
    (out / "before_after.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))


def cmd_sheet(args):
    service, ids, items, out = setup(args)
    path = out / "compare_records.jsonl"
    records = read_records(path) if path.is_file() and not args.rerun else cmd_compare(args)
    chosen, per_intent = [], {}
    for item in items:
        if item.qualitative and per_intent.get(item.intent, 0) < 4:
            chosen.append(item)
            per_intent[item.intent] = per_intent.get(item.intent, 0) + 1
    short = {i: n for i, n in per_intent.items() if n < 4}
    if short:
        print(f"WARNING: these intents have fewer than 4 sheet items: {short}")
    index = {(r["item_id"], r["model"]): r for r in records if r["style"] == "zero_shot" and r["improvement"] == "none"}
    rows = []
    print("\n" + RUBRIC + "\n")
    for item in chosen:
        print(f"[{item.id}] intent={item.intent}\n  Q: {item.question}")
        for model in ids:
            r = index.get((item.id, model))
            answer = (r["answer"] if r and r["api_ok"] else "(no answer: API error)")
            auto = "yes" if r and r.get("causal_flag") else "no"
            print(f"  - {model}: {answer}\n      fluency rater 1: __   fluency rater 2: __   causal language (auto hint: {auto}): __")
            rows.append(dict(item_id=item.id, intent=item.intent, question=item.question, model=model, answer=answer, fluency_rater1="", fluency_rater2="",
                             causal_language_auto=auto, causal_language_rater=""))
    with open(out / "qualitative_sheet.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n{len(chosen)} items x {len(ids)} models = {len(rows)} rows written to {out / 'qualitative_sheet.csv'} (fill the blank columns by hand)")


def _all_records(out: Path):
    cache = out / "cache.jsonl"
    if not cache.is_file():
        sys.exit(f"{cache} not found: run compare / shots / improve first")
    return read_records(cache)


def cmd_ping(args):
    """One tiny question per model: tells you in seconds if the key, the model name and the internet work (run this FIRST)."""
    from llm_layer.prompts import build_grounded_prompt
    service, ids, _, _ = setup(args)
    bundle = build_grounded_prompt("How many wins did Marco Bellini have in 2015?", "driver_performance", {"driver": "Marco Bellini", "season": 2015},
                                   [{"Driver": "Marco Bellini", "Wins": 3}], "Grand Prix results only.")
    hinted = set()
    for model in ids:
        r = service.generate(bundle, model)
        verdict = f"OK ({r.latency_s:.1f}s) -> {r.text[:80]!r}" if r.ok else f"FAILED [{r.kind}]: {r.error}"
        print(f"{model}: {verdict}")
        if not r.ok and r.kind == "error" and ("404" in r.error or "model_not_found" in r.error) and model not in hinted:
            from llm_layer.providers import available_models
            usable = available_models(service.models[model])
            hinted.add(model)
            if usable:
                print(f"   -> the provider rejected this model name. Models your key can use: {', '.join(usable)}\n      Put one of these in the 'model' field of models.json.")


def cmd_errors(args):
    """Error analysis (report section 6): every failed metric grouped by stage, with examples."""
    out = Path(args.out_dir)
    text = analysis.error_report(_all_records(out))
    (out / "error_analysis.md").write_text(text, encoding="utf-8")
    print(text)


def cmd_sheetscore(args):
    """After two raters filled results/qualitative_sheet.csv: mean fluency per model and rater, agreement, causal-language counts."""
    out = Path(args.out_dir)
    text = analysis.score_sheet(out / "qualitative_sheet.csv")
    (out / "qualitative_scores.md").write_text(text, encoding="utf-8")
    print(text)


def cmd_coverage(args):
    """Checks the items against templates_info (scope sentences, column meanings) so names from Member 2 are not silently ignored."""
    print(analysis.coverage_report(load_items(args.items)))


def cmd_report(args):
    """Collects every generated table into results/report_tables.md, ready to paste into the written report."""
    out = Path(args.out_dir)
    text = analysis.collect_report(out)
    (out / "report_tables.md").write_text(text, encoding="utf-8")
    print(f"wrote {out / 'report_tables.md'}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["compare", "shots", "improve", "sheet", "errors", "sheetscore", "coverage", "report", "ping", "all"])
    parser.add_argument("--items", default=str(DEFAULT_ITEMS))
    parser.add_argument("--models", default="models.json")
    parser.add_argument("--model-ids", nargs="+")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--dry-run", action="store_true", help="use the offline mock models")
    parser.add_argument("--fresh", action="store_true", help="ignore results/cache.jsonl and ask every model again")
    parser.add_argument("--rerun", action="store_true", help="sheet: call the models again instead of reusing results/compare_records.jsonl")
    args = parser.parse_args(argv)
    if args.command == "all":
        for step in (cmd_coverage, cmd_compare, cmd_shots, cmd_improve, cmd_sheet, cmd_errors, cmd_report):
            step(args)
    else:
        {"compare": cmd_compare, "shots": cmd_shots, "improve": cmd_improve, "sheet": cmd_sheet, "errors": cmd_errors,
         "sheetscore": cmd_sheetscore, "coverage": cmd_coverage, "report": cmd_report, "ping": cmd_ping}[args.command](args)


if __name__ == "__main__":
    main()
