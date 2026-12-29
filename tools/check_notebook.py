"""Run python tools/check_notebook.py from the repository root. No network needed."""

import csv
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit

CHARTS = {
    "ser": ("Sign error rate", True),
    "sign-f1": ("Sign F1 score", False),
    "exact": ("Exact line rate", False),
    "ur3-ser": ("Sign error rate", True),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def indexed(items, pattern):
    result = {}
    for item in items:
        key = item["id"]
        require(re.fullmatch(pattern, key) and key not in result, f"Invalid or duplicate ID {key}")
        result[key] = item
    return result


def validate_notes(book, readme):
    findings = indexed(book["findings"], r"[FL]-\d{4}")
    papers = indexed(book["literature"], r"[a-z][a-z0-9-]*")
    require(re.findall(r"^### ([FL]-\d+)$", readme, re.M) == list(findings), "README finding order differs")
    for key, entry in findings.items():
        date.fromisoformat(entry["date"])
        section = readme.split("### " + key, 1)[1].split("\n##", 1)[0]
        require(entry["topic"].strip() and entry["date"] in section, f"Bad metadata for {key}")
        require(entry["outcome"] in {"positive", "negative", "mixed", "inconclusive"}, key)
        for field in ("title", "hypothesis", "result", "implication"):
            require(entry[field].strip() and entry[field] in section, f"{key} missing {field}")
        for field, targets in (("related", findings), ("sources", papers)):
            refs = entry[field]
            require(len(set(refs)) == len(refs) and key not in refs and set(refs) <= targets.keys(),
                    f"{key} has invalid {field}")
        for item in entry["related"]:
            require(f"[{item}](#{item.lower()})" in section, f"{key} lacks link to {item}")
        for item in entry["sources"]:
            require(papers[item]["url"] in section, f"{key} lacks citation for {item}")
    for key, paper in papers.items():
        url = urlsplit(paper["url"])
        require(url.scheme == "https" and url.hostname and not url.username, f"Bad source URL for {key}")
        require(f"[{paper['title']}]({paper['url']})" in readme, f"Missing citation for {key}")
    return findings


def rows(name):
    with (Path("benchmark") / name).open(encoding="utf-8-sig", newline="") as f:
        yield from csv.DictReader(f, delimiter="," if name.endswith(".csv") else "\t")


def measurements(systems):
    roster = {(r["code"], r["tablet_id"]) for r in rows("tablets.csv") if r["scored"] == "yes"}
    sizes = Counter(code for code, _ in roster)
    require(len(roster) == 2629 and sizes["ed3"] == 149 and sizes["ur3"] == 458, "Unexpected roster")
    counts = defaultdict(Counter)
    seen = defaultdict(set)
    references = {}
    for r in rows("counts.tsv"):
        model, code = r["system"], r["code"]
        if model not in systems:
            continue
        key = code, r["tablet_id"]
        require(key in roster and key not in seen[model], f"Unexpected or repeated tablet {model} {key}")
        seen[model].add(key)
        ref = r["visible"], r["eligible"], r["cohort"]
        require(references.setdefault(key, ref) == ref, f"Reference differs for {key}")
        counts[model, code].update({k: int(r[k]) for k in
            ("visible", "edits", "recovered", "wrong", "signs", "exact", "eligible")})
    for model in systems:
        require(seen[model] == roster, f"Incomplete roster for {model}")
    for r in rows("training_links.tsv"):
        model, code = r["model"], r["code"]
        if model not in systems:
            continue
        linked = sum(int(r[k]) for k in ("direct", "alias", "related", "possible"))
        require(int(r["objects"]) == sizes[code] and linked == int(r["linked"]) <= sizes[code]
                and "linked" not in counts[model, code], f"Invalid exposure for {model} {code}")
        counts[model, code]["linked"] = linked
    require(all("linked" in c for c in counts.values()), "Missing training links")
    return counts, set(sizes) - {"ed3"}


def metrics(c):
    # Precision credits output signs. Recall counts recovered reference signs.
    precision = (c["signs"] - c["wrong"]) / c["signs"]
    recall = c["recovered"] / c["visible"]
    return {"ser": c["edits"] / c["visible"], "exact": c["exact"] / c["eligible"],
            "sign-f1": 2 * precision * recall / (precision + recall)}


def main():
    book = json.loads(Path("notebook/index.json").read_text(encoding="utf8"))
    readme = Path("notebook/README.md").read_text(encoding="utf8")
    require(book["version"] == 1, "Unknown notebook version")
    findings = validate_notes(book, readme)
    charts = indexed(book["series"], r"[a-z][a-z0-9-]*")
    require(charts.keys() == CHARTS.keys(), "Missing or unexpected chart")
    systems = {r["system"]: r["trained_date_local"] for r in rows("systems.tsv") if r["trained_date_local"]}
    order = sorted(systems, key=systems.get)
    require(len(order) == 12, "Unexpected dated reader count")
    counts, nine = measurements(systems)
    for chart, (name, lower) in CHARTS.items():
        s = charts[chart]
        require(s["unit"] == "%" and s["metric"] == name and s["lowerBetter"] is lower, f"Bad scale for {chart}")
        require([p["system"] for p in s["points"]] == order, f"Missing or misordered reader in {chart}")
    for i, model in enumerate(order):
        combined = sum((counts[model, c] for c in nine), Counter())
        ur = counts[model, "ur3"]
        rates = metrics(combined)
        rates["ur3-ser"] = ur["edits"] / ur["visible"]
        label = charts["ser"]["points"][i]["label"]
        for chart, fraction in rates.items():
            p = charts[chart]["points"][i]
            context = f"{chart} / {model}"
            require(p["label"] == label and label.strip() and p["date"] == systems[model], f"Bad label or date for {context}")
            require(p["source"] in findings and findings[p["source"]]["date"] >= p["date"], f"Bad evidence for {context}")
            require(p["linked"] == (ur if chart == "ur3-ser" else combined)["linked"], f"Wrong training links for {context}")
            cohort = ur if chart == "ur3-ser" else combined
            require(all(p[k] == cohort[k] for k in ("exact", "eligible")), f"Line count mismatch for {context}")
            require(p["value"] == round(100 * fraction, 2), f"Score mismatch for {context}")
        values = [f"{100 * rates[k]:.2f}%" for k in CHARTS]
        cells = [systems[model], label, *values[:3], str(combined["linked"]), values[3], str(ur["linked"])]
        require("| " + " | ".join(cells) + " |" in readme, f"README scores differ for {model}")
    print(f"Verified {len(findings)} findings and {len(charts)*len(order)} chart points.")


if __name__ == "__main__":
    main()
