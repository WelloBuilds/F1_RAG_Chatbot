"""Offline stand-ins for language models. They exist ONLY to test the pipeline and the metrics without internet or API keys
(the behaviours are deliberately imperfect so that the metrics have something to detect). Never report their numbers as results."""
import re

REFUSAL_EXACT = "I don't have the knowledge to answer that from the Formula 1 knowledge graph."


class MockFailure(Exception):
    pass


def latency_of(model: str) -> float:
    return 1.5 if model == "slow" else 0.05


def _results_block(prompt: str):
    index = prompt.rfind("Retrieved results (")
    rows = []
    for line in prompt[index:].splitlines()[1:]:
        match = re.match(r"^\d+\.\s+(.*)$", line.strip())
        if not match:
            break
        rows.append(dict(part.split("=", 1) for part in match.group(1).split(" | ") if "=" in part))
    return rows


def _scope(prompt: str) -> str:
    found = re.findall(r"Scope of the data: (.*)", prompt)
    return found[-1] if found else ""


def _row_sentence(row: dict) -> str:
    return ", ".join(f"{key.replace('_', ' ')} {value}" for key, value in row.items())


def _faithful_grounded(prompt: str) -> str:
    rows = _results_block(prompt)
    if not rows:
        return "I don't have the knowledge to answer that: the retrieved results are empty, so the context is insufficient."
    return "The retrieved results show: " + "; ".join(_row_sentence(r) for r in rows[:5]) + f". Scope: {_scope(prompt)}"


def _explanation_parts(prompt: str):
    def block(header, stop):
        match = re.search(re.escape(header) + r"\n(.*?)\n" + re.escape(stop), prompt, re.S)
        items = []
        for line in (match.group(1).splitlines() if match else []):
            m = re.match(r"^- (.+?) \((\w+) = (.+?)\): ([+-][\d.]+) \((\w+)\)", line)
            if m:
                items.append(dict(label=m.group(1), name=m.group(2), shap=float(m.group(4)), strength=m.group(5)))
        return items
    up = block("Strongest contributions that RAISED the probability:", "Strongest contributions that LOWERED")
    down = block("Strongest contributions that LOWERED the probability:", "Global importance")
    values = re.findall(r"^- (.+?) \((\w+)\) = ", prompt, re.M)
    who = re.search(r"Scored driver and race: (.+?) at ", prompt)
    out = re.search(r"podium probability = ([\d.]+); decision threshold = ([\d.]+); predicted class = (.+)", prompt)
    actual = re.search(r"Actual finish: (.+)", prompt)
    return up, down, values, (who.group(1) if who else "the driver"), (out.groups() if out else ("0", "0", "n/a")), (actual.group(1) if actual else "not available")


def _faithful_explanation(prompt: str, only_top: bool = False) -> str:
    up, down, values, driver, (prob, thr, cls), actual = _explanation_parts(prompt)
    text = [f"The model gave {driver} a podium probability of {prob} (threshold {thr}): {cls}."]
    if up:
        text.append(f"It leaned most on {up[0]['label']}, which pushed its estimate up {up[0]['strength']}.")
    if down and not only_top:
        text.append(f"{down[0]['label']} pulled the estimate down {down[0]['strength']}.")
    if len(up) > 1 and not only_top:
        text.append(f"{up[1]['label']} also nudged it up.")
    if len(down) > 1 and not only_top:
        text.append(f"{down[1]['label']} also pulled it down.")
    if actual != "not available":
        text.append(f"The actual finish was {actual}.")
    return " ".join(text)


def _sloppy_explanation(prompt: str) -> str:
    up, down, values, driver, (prob, thr, cls), actual = _explanation_parts(prompt)
    listed = {f["name"] for f in up + down}
    stranger = next((label for label, name in values if name not in listed), None)
    text = [f"The model gave {driver} a podium probability of {prob}: {cls}."]
    if up:
        text.append(f"{up[0]['label']} pulled the estimate down, which caused the lower rating.")        # wrong direction + causal wording
    if stranger:
        text.append(f"Mostly because of {stranger}, the model was confident.")                           # a feature that is not among the top ones
    return " ".join(text)


def respond(model: str, prompt: str) -> str:
    explanation = "Scored driver and race:" in prompt
    if model == "failing":
        raise MockFailure("simulated outage")
    if explanation:
        if model == "sloppy" and "Mention the strongest positive" not in prompt:
            return _sloppy_explanation(prompt)
        return _faithful_explanation(prompt, only_top=(model == "terse" and "EXAMPLE" not in prompt))
    rows = _results_block(prompt)
    if model == "sloppy":
        base = _faithful_grounded(prompt)
        return base if "check silently" in prompt or not rows else base + " That is 7 more than the previous season and Fernando Alonso was close behind."
    if model == "terse":
        if "EXAMPLES (worked" in prompt or "Put the direct answer first" in prompt:
            return _faithful_grounded(prompt)
        return f"{list(rows[0].values())[0]}." if rows else "I don't have the knowledge to answer that: the context is insufficient."
    if model == "bluffer":
        if not rows:
            return REFUSAL_EXACT if "reply exactly" in prompt else "Max Verstappen won 15 races that season."
        return _faithful_grounded(prompt)
    return _faithful_grounded(prompt)          # "faithful", "slow" and anything else
