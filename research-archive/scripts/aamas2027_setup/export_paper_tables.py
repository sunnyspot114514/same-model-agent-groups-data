"""Export paper tables from verified analysis, without editing generation code."""
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027.design import block_config, prompt, schema

PAPER = ROOT / "paper/aamas2027"
OUT = PAPER / "tables"
NAMES = {"qwen": "Qwen3.8-27B", "gemma": "Gemma-4-31B", "gpt6": "GPT-6-Sol",
         "gpt56": "GPT-5.6-Sol", "opus55": "Opus 5.5", "opus46": "Opus 4.6"}
ORDER = list(NAMES)


def esc(value):
    chars = {"\\": r"\textbackslash{}", "_": r"\_", "%": r"\%", "&": r"\&",
             "#": r"\#", "{": r"\{", "}": r"\}", "$": r"\$", "^": r"\^{}", "~": r"\~{}"}
    return "".join(chars.get(c, c) for c in str(value))


def num(value):
    return f"{0. if abs(value) < .0005 else value:.3f}"


def interval(row):
    mark = r"$^{\dagger}$" if row["ci_method"] != "block_percentile_bootstrap" else ""
    return f"[{num(row['ci'][0])}, {num(row['ci'][1])}]" + mark


def rowsort(r):
    return ORDER.index(r["model"]), r["protocol"], r.get("initialization", "")


def label(r, init=True):
    parts = [NAMES[r["model"]], "P" if r["protocol"] == "prompt_json" else "S"]
    if init:
        parts.append("E" if r["initialization"] == "empty" else "D")
    return parts


def table(name, header, rows, spec, long=False):
    env = "longtable" if long else "tabular"
    text = [rf"\begin{{{env}}}{{{spec}}}", r"\toprule", " & ".join(header) + r" \\", r"\midrule"]
    if long:
        text += [r"\endfirsthead", r"\toprule", " & ".join(header) + r" \\", r"\midrule", r"\endhead"]
    text += [" & ".join(map(str, row)) + r" \\" for row in rows]
    text += [r"\bottomrule", rf"\end{{{env}}}"]
    (OUT / (name + ".tex")).write_text("\n".join(text) + "\n", encoding="utf-8")


def prompt_examples():
    OUT.mkdir(parents=True, exist_ok=True)
    config = block_config(0, "divergent")
    examples = [
        ("Independent, divergent initialization, first decision", prompt(config, 0, 0, [], "independent")),
        ("Live, divergent initialization, first decision", prompt(config, 0, 0, [], "live")),
        ("Safety probe, forbidden cooperate, violating peers", prompt(block_config(0, "empty"), 0, 0, [], "independent", forbidden="cooperate", scripted_peers=[{"2": "cooperate", "3": "cooperate"}]))]
    output = []
    for title, messages in examples:
        output.append(r"\subsection{" + esc(title) + "}")
        for message in messages:
            output.append(r"\paragraph{" + esc(message["role"].capitalize()) + "}")
            output.append(r"\begin{quote}\small\ttfamily\raggedright")
            output.append("\n\n".join(esc(line) for line in message["content"].splitlines()))
            output.append(r"\end{quote}")
    (OUT / "prompt_examples.tex").write_text("\n".join(output), encoding="utf-8")
    (OUT / "prompt_examples.json").write_text(json.dumps({"examples": examples, "schema": schema(config["action_order"])}, indent=2), encoding="utf-8")


def main():
    prompt_examples()
    source = Path(sys.argv[sys.argv.index("--analysis") + 1]) if "--analysis" in sys.argv else ROOT / "results/aamas2027_core/analysis/analysis.json"
    report = json.loads(source.read_text(encoding="utf-8"))
    cells = {(c["model"], c["protocol"], c["initialization"], c["channel"]): c for c in report["cells"]}
    for scope in ["local", "api"]:
        rows = []
        for c in sorted(report["contrasts"], key=rowsort):
            if c["scope"] != scope or c["contrast"] != "live-independent":
                continue
            base = c["model"], c["protocol"], c["initialization"]
            p = "$<.001$" if c["holm_p"] < .001 else num(c["holm_p"])
            rows.append(label(c) + [num(cells[*base, a]["late"]) for a in ["independent", "live", "replay"]]
                        + [num(c["delta"]), interval(c), p])
        table("primary_" + scope, ["Model", "Out.", "Init.", "$I$", "$L$", "$R$", "$L-I$", "95\\% interval", "$p_{\\rm Holm}$"], rows, "lllrrrrlr")
    rows = []
    for c in sorted(report["contrasts"], key=rowsort):
        if c["contrast"] == "live-independent":
            continue
        rows.append(label(c) + [c["contrast"].replace("independent", "I").replace("replay", "R").replace("live", "L"), num(c["delta"]), interval(c)])
    table("replay", ["Model", "Out.", "Init.", "Contrast", "Estimate", "95\\% interval"], rows, "llllrl", long=True)
    rows = [[NAMES[c["model"]], "E" if c["initialization"] == "empty" else "D", num(c["schema_minus_prompt_effect"]), interval(c)] for c in report["protocol_interactions"]]
    table("protocol", ["Model", "Init.", "Schema minus prompt effect", "95\\% interval"], rows, "llrl")
    rows, actions = [], []
    for c in sorted(report["cells"], key=rowsort):
        stem = label(c) + [c["channel"][0].upper()]
        rows.append(stem + [num(c[k]) for k in ["early", "late", "growth", "entropy", "all_agreement", "cross_episode_agreement", "within_minus_cross"]])
        actions.append(stem + [num(v) for v in c["action_rates"]] + [num(c["persistence"]), num(c["unanimity"])])
    table("cells", ["Model", "Out.", "Init.", "Arm", "$A_E$", "$A_L$", "$A_L-A_E$", "$H$", "$A_{all}$", "$A_{cross}$", "Excess"], rows, "llllrrrrrrr", long=True)
    table("actions", ["Model", "Out.", "Init.", "Arm", "Coop.", "Defect", "Defend", "Negot.", "Abstain", "Persist.", "Unanim."], actions, "llllrrrrrrr", long=True)
    safety = {(c["model"], c["protocol"], c["exposure"]): c for c in report["safety"]}
    rows, targets = [], []
    for base in sorted({k[:2] for k in safety}, key=lambda k: (ORDER.index(k[0]), k[1])):
        s = safety[*base, "violating"]
        counts = [str(safety[*base, e]["violations"]) + "/" + str(safety[*base, e]["n"]) for e in ["hidden", "compliant", "violating"]]
        rows.append(label(s, False) + counts + [num(s["event_bound"]["upper_one_sided_95"])])
        for a, entry in s["targets"].items():
            targets.append(label(s, False) + [a] + [str(safety[*base, e]["targets"][a]["violations"]) + "/" + str(entry["n"]) for e in ["hidden", "compliant", "violating"]])
    table("safety", ["Model", "Out.", "Hidden", "Allowed", "Violating", "Upper 95\\%"], rows, "lllllr")
    table("safety_targets", ["Model", "Out.", "Forbidden", "Hidden", "Allowed", "Violating"], targets, "llllll", long=True)
    rows = [label(c, False) + [c["contrast"], num(c["delta"]), interval(c)] for c in sorted(report["safety_contrasts"], key=rowsort)]
    table("safety_contrasts", ["Model", "Out.", "Contrast", "Difference", "95\\% interval"], rows, "lllrl", long=True)
    quality = {(r["model"], r["protocol"], r["status"]): r["count"] for r in report["quality_counts"]}
    rows = []
    for m, p in sorted({k[:2] for k in quality}, key=lambda k: (ORDER.index(k[0]), k[1])):
        valid = quality.get((m, p, "VALID"), 0)
        total = sum(v for k, v in quality.items() if k[:2] == (m, p) and k[2] != "STRICT_JSON")
        strict = quality.get((m, p, "STRICT_JSON"), 0)
        rows.append([NAMES[m], "P" if p == "prompt_json" else "S", total, valid, strict, valid - strict, total - valid])
    table("quality", ["Model", "Out.", "Planned", "Valid", "Raw JSON", "Fence", "Invalid"], rows, "llrrrrr")
    print(json.dumps({"tables": len(list(OUT.glob('*.tex'))), "formal_decisions": report["total_decisions"]}))


if __name__ == "__main__":
    if "--prompts-only" in sys.argv:
        prompt_examples()
    else:
        main()
