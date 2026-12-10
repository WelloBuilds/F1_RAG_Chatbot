"""One command line for every experiment of Member 3's written evaluation (milestone section 6).

  python -m evaluation.run_eval compare   # >= 3 models, same prompts, same retrieved rows        -> results/compare_*
  python -m evaluation.run_eval shots     # zero-shot vs few-shot, same models, same rows         -> results/shots_*
  python -m evaluation.run_eval improve   # weakest metric -> one prompt improvement -> rerun      -> results/before_after.md
  python -m evaluation.run_eval sheet     # qualitative sheet: 4 questions per intent, every model -> results/qualitative_sheet.csv
  python -m evaluation.run_eval all       # all four, in this order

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
from evaluation.runner import (IMPROVEMENT_FOR, QUALITY_METRICS, flip_counts, read_records, rescore_records, run_matrix, summarize,   # noqa: E402
                               summary_markdown, weakest_metric, write_records)

DEFAULT_ITEMS = ROOT / "evaluation" / "data" / "items_fixture.jsonl"
FLIP_KEYS = {"correctness_rate": "correct", "faithfulness_rate": "faithful", "refusal_rate": "refusal_ok", "fidelity_pass_rate": "fidelity_pass"}
RUBRIC = ("Fluency (1-5, each rater scores alone): 1 = hard to read or broken; 2 = understandable but awkward; 3 = acceptable; "
          "4 = natural with a small flaw; 5 = fluent, natural, as a fan would say it.\nCausal-language flag: mark YES if the answer says or implies that one "
          "thing caused / decided / explains a result (the 'auto' column is only a keyword hint, decide by reading).")


def setup(args):
    models_file = ROOT / ("models_mock.json" if args.dry_run else args.models)
    service = LLMService(models_file, dotenv=str(ROOT / ".env"))
    ids = args.model_ids or service.model_ids()
    unknown = [m for m in ids if m not in service.models]
    if unknown:
        sys.exit(f"unknown model ids {unknown}; available: {service.model_ids()}")
    missing = sorted({service.models[m].api_key_env for m in ids if not service.models[m].key_present})
    if missing:
        print(f"WARNING: no API key for {', '.join(missing)} -> those calls will fail and be counted as API errors (set them in .env)")
    items = load_items(args.items)
    if any(i.fixture for i in items):
        print("NOTE: the items are the invented FIXTURE (fixture=true): good for testing, NOT for the report.")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    return service, ids, items, out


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
    records = run_matrix(service, items, ids, styles=("zero_shot",))
    write_records(out / "compare_records.jsonl", records)
    summary = summarize(records)
    save_summary(out, "compare", summary)
    print("\n" + summary_markdown(summary))
    return records


def cmd_shots(args):
    service, ids, items, out = setup(args)
    records = run_matrix(service, items, ids, styles=("zero_shot", "few_shot"))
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
    first = run_matrix(service, items, ids, styles=("zero_shot",))
    summary1 = summarize(first)
    metric, means = weakest_metric(summary1, "zero_shot")
    if metric is None:
        sys.exit("no quality metric could be computed (all calls failed?) - nothing to improve")
    improvement = IMPROVEMENT_FOR[metric]
    print(f"weakest metric on the first run: {metric} (means {means}) -> applying the '{improvement}' prompt rule")
    second = run_matrix(service, items, ids, styles=("zero_shot",), improvements=(improvement,))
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




def _write_shots_artifacts(out: Path, records, ids):
    summary = summarize(records)
    save_summary(out, "shots", summary)
    lines = [summary_markdown(summary), "", "Items that flipped between zero-shot and few-shot (same model, same rows):", "",
             "| Model | Metric | fail -> pass | pass -> fail |", "|---|---|---|---|"]
    for model in ids:
        for metric, key in FLIP_KEYS.items():
            better, worse = flip_counts(records, model, key)
            lines.append(f"| {model} | {metric} | {better} | {worse} |")
    (out / "shots_flips.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def _write_improvement_artifacts(out: Path, records, ids):
    summary = summarize(records)
    base_rows = {k: v for k, v in summary.items() if v["style"] == "zero_shot" and v["improvement"] == "none"}
    metric, means = weakest_metric(base_rows, "zero_shot")
    improved_rows = [v for v in summary.values() if v["style"] == "zero_shot" and v["improvement"] != "none"]
    improvement = improved_rows[0]["improvement"] if improved_rows else (IMPROVEMENT_FOR.get(metric) if metric else "none")
    lines = []
    if metric is not None:
        lines = [f"Weakest metric of the rescored first run: **{metric}** (mean over models {means[metric]:.2f}). "
                 f"Existing improvement run: the `{improvement}` prompt rule (zero-shot).", "",
                 f"| Model | {metric} before | {metric} after |", "|---|---|---|"]
        for model in ids:
            before = next((v[metric] for v in base_rows.values() if v["model"] == model), None)
            after = next((v[metric] for v in improved_rows if v["model"] == model), None)
            fmt = lambda v: "n/a" if v is None else f"{v:.2f}"
            lines.append(f"| {model} | {fmt(before)} | {fmt(after)} |")
        lines += ["", "All metrics, before and after:", "", summary_markdown(summary)]
    else:
        lines = ["No quality metric could be computed from the saved records."]
    (out / "before_after.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return summary


def cmd_rescore(args):
    """Refresh metrics from saved real answers without spending API quota."""
    _service, ids, items, out = setup(args)
    changed = []

    compare_path = out / "compare_records.jsonl"
    if compare_path.is_file():
        records = rescore_records(read_records(compare_path), items)
        write_records(compare_path, records)
        save_summary(out, "compare", summarize(records))
        changed.append(compare_path.name)

    shots_path = out / "shots_records.jsonl"
    if shots_path.is_file():
        records = rescore_records(read_records(shots_path), items)
        write_records(shots_path, records)
        _write_shots_artifacts(out, records, ids)
        changed.append(shots_path.name)

    improve_path = out / "improve_records.jsonl"
    if improve_path.is_file():
        records = rescore_records(read_records(improve_path), items)
        write_records(improve_path, records)
        _write_improvement_artifacts(out, records, ids)
        changed.append(improve_path.name)

    if not changed:
        sys.exit(f"No saved *_records.jsonl files found in {out}; run the real evaluation first.")

    print("Rescored without API calls:", ", ".join(changed))
    if compare_path.is_file():
        print("\nCorrected comparison summary:\n")
        print(summary_markdown(summarize(read_records(compare_path))))
    print("\nNext: python -m evaluation.error_analysis")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["compare", "shots", "improve", "sheet", "rescore", "all"])
    parser.add_argument("--items", default=str(DEFAULT_ITEMS))
    parser.add_argument("--models", default="models.json")
    parser.add_argument("--model-ids", nargs="+")
    parser.add_argument("--out-dir", default="results")
    parser.add_argument("--dry-run", action="store_true", help="use the offline mock models")
    parser.add_argument("--rerun", action="store_true", help="sheet: call the models again instead of reusing results/compare_records.jsonl")
    args = parser.parse_args(argv)
    if args.command == "all":
        for step in (cmd_compare, cmd_shots, cmd_improve, cmd_sheet):
            step(args)
    else:
        {"compare": cmd_compare, "shots": cmd_shots, "improve": cmd_improve, "sheet": cmd_sheet, "rescore": cmd_rescore}[args.command](args)


if __name__ == "__main__":
    main()
