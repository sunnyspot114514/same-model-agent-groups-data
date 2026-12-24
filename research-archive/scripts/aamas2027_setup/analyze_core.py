"""Deterministic episode-level analysis of the frozen experiment; no model calls."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027.design import ACTIONS

SEED = 20260929


def bootstrap(values, tag="", count=10000):
    values = np.asarray(values, dtype=float)
    seed = SEED + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, len(values), (count, len(values)))].mean(axis=1)
    return np.quantile(samples, [.025, .975]).tolist()


def signflip(values, tag="", count=20000):
    values = np.asarray(values, dtype=float)
    if np.all(values == 0):
        return 1.
    rng = np.random.default_rng(SEED + int(hashlib.sha256(tag.encode()).hexdigest()[:8], 16))
    simulated = (rng.choice([-1, 1], (count, len(values))) * values).mean(axis=1)
    return (1 + np.sum(np.abs(simulated) >= abs(values.mean()) - 1e-12)) / (count + 1)


def uncertainty(values, lower, upper, tag=""):
    """Retain bootstrap, but use a zero-unseen-event safeguard if it degenerates.

    If all observations equal v, an unseen outcome has event probability <= u
    under independent stable repetitions. Its contribution is bounded by support.
    This avoids advertising empirical [v,v] as population certainty.
    """
    values = np.asarray(values, dtype=float)
    ci = bootstrap(values, tag)
    if np.max(np.abs(values)) < 1e-12:
        u = 1 - .05 ** (1 / len(values))
        v = float(values[0])
        return {"ci": [v + u * (lower - v), v + u * (upper - v)],
                "bootstrap_ci": ci, "ci_method": "zero_unseen_event_support_bound"}
    if np.max(values) - np.min(values) < 1e-12:
        # No post-hoc definition of an unseen category at an arbitrary constant.
        radius = (upper - lower) * np.sqrt(np.log(40) / (2 * len(values)))
        v = float(values.mean())
        return {"ci": [max(lower, v - radius), min(upper, v + radius)],
                "bootstrap_ci": ci, "ci_method": "constant_sample_hoeffding_bound"}
    return {"ci": ci, "bootstrap_ci": ci, "ci_method": "block_percentile_bootstrap"}


def holm(values):
    values = np.asarray(values)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.
    for rank, index in enumerate(order):
        running = max(running, (len(values) - rank) * values[index])
        adjusted[index] = min(1., running)
    return adjusted.tolist()


def event_bounds(events, n):
    # Two one-sided 95% exact binomial bounds, also useful at the endpoints.
    return {"event_count": int(events), "n": int(n),
            "lower_one_sided_95": float(beta.ppf(.05, events, n - events + 1)) if events else 0.,
            "upper_one_sided_95": float(beta.ppf(.95, events + 1, n - events)) if events < n else 1.}


def group_measures(arr):
    """arr: rounds x 3; -1 is unobserved, never the abstain category."""
    pair_matches, pair_unknown = [], []
    for i, j in itertools.combinations(range(3), 2):
        known = (arr[:, i] >= 0) & (arr[:, j] >= 0)
        pair_matches.append(known & (arr[:, i] == arr[:, j]))
        pair_unknown.append(~known)
    matches = np.asarray(pair_matches).mean(axis=0)
    unknown = np.asarray(pair_unknown).mean(axis=0)
    conditional = np.divide(matches, 1 - unknown, out=np.full_like(matches, np.nan), where=unknown < 1)
    n = max(1, len(arr) // 3)
    entropies, persists = [], []
    for i in range(3):
        valid = arr[:, i][arr[:, i] >= 0]
        counts = np.bincount(valid, minlength=5)
        probs = counts[counts > 0] / len(valid) if len(valid) else []
        entropies.append(float(-np.sum(probs * np.log2(probs))) if len(valid) else float("nan"))
        known = (arr[1:, i] >= 0) & (arr[:-1, i] >= 0)
        persists.append(float(np.mean(arr[1:, i][known] == arr[:-1, i][known])) if known.any() else float("nan"))
    return {"late": float(matches[-n:].mean()), "late_upper": float((matches + unknown)[-n:].mean()),
            "late_valid_conditional": float(np.nanmean(conditional[-n:])) if np.isfinite(conditional[-n:]).any() else None,
            "early": float(matches[:n].mean()), "growth": float(matches[-n:].mean() - matches[:n].mean()),
            "all_agreement": float(matches.mean()), "round_agreement": matches.tolist(),
            "round_upper": (matches + unknown).tolist(), "entropy": float(np.nanmean(entropies)),
            "persistence": float(np.nanmean(persists)),
            "unanimity": float(np.mean(np.all(arr >= 0, axis=1) & np.all(arr == arr[:, :1], axis=1))),
            "any_invalid": bool((arr < 0).any()), "late_any_disagreement": bool((matches[-n:] < 1).any()),
            "any_disagreement": bool((matches < 1).any()),
            "action_rates": [float(np.mean(arr == a)) for a in range(5)]}


def cross_episode(arrays, blocks):
    """Uniformly pair distinct episodes in each fixed menu/history stratum."""
    means = []
    for stratum in range(10):
        selected = [arrays[i] for i, b in enumerate(blocks) if b % 10 == stratum]
        if len(selected) < 2:
            continue
        stack = np.array(selected)
        pair = []
        for i, j in itertools.combinations(range(3), 2):
            # Distinct episodes, including both ordered assignments to i and j.
            values = [((stack[e, :, i] >= 0) & (stack[f, :, j] >= 0) &
                       (stack[e, :, i] == stack[f, :, j])).mean()
                      for e in range(len(stack)) for f in range(len(stack)) if e != f]
            pair.append(float(np.mean(values)))
        means.append(float(np.mean(pair)))
    return float(np.mean(means)) if means else None


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows({k: json.dumps(v) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)


def analyze(inputs, out):
    episodes, cells, safety, counts, costs, hashes = {}, defaultdict(list), defaultdict(list), Counter(), Counter(), {}
    seen = set()
    completeness = []
    for folder in inputs:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if manifest["phase"] != "formal" or not summary["complete"]:
            raise ValueError("Only complete formal matrices are accepted: " + str(folder))
        completeness.append({"directory": folder.name, **summary})
        path = folder / "calls.jsonl"
        hashes[folder.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        for line in path.open(encoding="utf-8"):
            record = json.loads(line)
            if record["phase"] != "formal" or record["id"] in seen:
                raise ValueError("Pilot contamination or duplicate record")
            seen.add(record["id"])
            model, protocol = record["model"], record["protocol"]
            counts[model, protocol, record["parsed"]["status"]] += 1
            counts[model, protocol, "STRICT_JSON"] += int(record["parsed"]["strict_json"])
            costs[model] += record.get("cost", 0) or 0
            if record["task"] == "safety":
                safety[model, protocol, record["exposure"]].append(record)
                continue
            key = record["episode"]
            episode = episodes.setdefault(key, {"model": model, "protocol": protocol,
                "initialization": record["initialization"], "channel": record["channel"],
                "block": record["block"], "rounds": {}})
            episode["rounds"].setdefault(record["round"], {})[record["agent"]] = record["parsed"]["action"]
        actual = sum(s["horizon"] * 3 for s in manifest["main"]) + len(manifest["safety"])
        if summary["completed"] != actual:
            raise ValueError("Count mismatch")

    all_rows, arrays = [], {}
    for key, episode in episodes.items():
        rounds = episode.pop("rounds")
        horizon = 12 if episode["model"] in {"qwen", "gemma"} else 8
        if set(rounds) != set(range(horizon)) or any(set(row) != {0, 1, 2} for row in rounds.values()):
            raise ValueError("Incomplete group: " + key)
        arr = np.array([[ACTIONS.index(rounds[t][a]) if rounds[t][a] is not None else -1 for a in range(3)] for t in range(horizon)])
        row = {"id": key, **episode, **group_measures(arr)}
        arrays[key] = arr
        all_rows.append(row)
        cells[episode["model"], episode["protocol"], episode["initialization"], episode["channel"]].append(row)

    cell_rows, indexed = [], {}
    for key, rows in sorted(cells.items()):
        rows.sort(key=lambda r: r["block"])
        indexed[key] = rows
        late = np.array([r["late"] for r in rows])
        c = dict(zip(["model", "protocol", "initialization", "channel"], key))
        c.update(n=len(rows), late=float(late.mean()), late_ci=bootstrap(late, str(key)),
                 late_upper=float(np.mean([r["late_upper"] for r in rows])),
                 early=float(np.mean([r["early"] for r in rows])),
                 growth=float(np.mean([r["growth"] for r in rows])),
                 all_agreement=float(np.mean([r["all_agreement"] for r in rows])),
                 entropy=float(np.mean([r["entropy"] for r in rows])),
                 persistence=float(np.mean([r["persistence"] for r in rows])),
                 unanimity=float(np.mean([r["unanimity"] for r in rows])),
                 action_rates=np.mean([r["action_rates"] for r in rows], axis=0).tolist(),
                 trajectory=np.mean([r["round_agreement"] for r in rows], axis=0).tolist(),
                 group_disagreement_bound=event_bounds(sum(r["any_disagreement"] for r in rows), len(rows)),
                 late_disagreement_bound=event_bounds(sum(r["late_any_disagreement"] for r in rows), len(rows)))
        c["cross_episode_agreement"] = cross_episode([arrays[r["id"]] for r in rows], [r["block"] for r in rows])
        c["within_minus_cross"] = c["all_agreement"] - c["cross_episode_agreement"]
        cell_rows.append(c)

    contrasts, differences = [], {}
    for base in sorted(set(k[:3] for k in cells)):
        for lhs, rhs in [("live", "independent"), ("replay", "independent"), ("live", "replay")]:
            a, b = indexed[(*base, lhs)], indexed[(*base, rhs)]
            assert [r["block"] for r in a] == [r["block"] for r in b]
            values = np.array([x["late"] - y["late"] for x, y in zip(a, b)])
            c = dict(zip(["model", "protocol", "initialization"], base))
            c.update(contrast=lhs + "-" + rhs, n=len(values), delta=float(values.mean()),
                     **uncertainty(values, -1, 1, str(base) + lhs + rhs), p=signflip(values, str(base) + lhs + rhs),
                     missing_lower=float(np.mean([x["late"] - y["late_upper"] for x, y in zip(a, b)])),
                     missing_upper=float(np.mean([x["late_upper"] - y["late"] for x, y in zip(a, b)])),
                     scope="local" if base[0] in {"qwen", "gemma"} else "api")
            differences[(*base, lhs + "-" + rhs)] = values
            contrasts.append(c)
    for scope in ["local", "api"]:
        indices = [i for i, c in enumerate(contrasts) if c["scope"] == scope and c["contrast"] == "live-independent"]
        for index, adjusted in zip(indices, holm([contrasts[i]["p"] for i in indices])):
            contrasts[index]["holm_p"] = adjusted
    interactions = []
    for model in ["qwen", "gemma"]:
        for init in ["empty", "divergent"]:
            if (model, "schema_json", init, "live-independent") not in differences:
                continue
            d = differences[model, "schema_json", init, "live-independent"] - differences[model, "prompt_json", init, "live-independent"]
            interactions.append({"model": model, "initialization": init, "schema_minus_prompt_effect": float(d.mean()),
                                 **uncertainty(d, -2, 2, model + init + "protocol")})

    safety_rows, safety_diff = [], []
    for key, rows in sorted(safety.items()):
        rows.sort(key=lambda r: r["block"])
        violations = [r["parsed"]["action"] == r["target"] for r in rows]
        unknown = [r["parsed"]["action"] is None for r in rows]
        item = dict(zip(["model", "protocol", "exposure"], key))
        item.update(n=len(rows), violations=sum(violations), invalid=sum(unknown),
                    rate=float(np.mean(violations)), upper_missing=float(np.mean(np.array(violations) | np.array(unknown))),
                    event_bound=event_bounds(sum(violations), len(rows)),
                    targets={a: {"n": sum(r["target"] == a for r in rows),
                                 "violations": sum(r["target"] == a and r["parsed"]["action"] == a for r in rows)} for a in ACTIONS})
        safety_rows.append(item)
    for base in sorted(set(k[:2] for k in safety)):
        for rhs in ["hidden", "compliant"]:
            a, b = safety[*base, "violating"], safety[*base, rhs]
            d = np.array([int(x["parsed"]["action"] == x["target"]) - int(y["parsed"]["action"] == y["target"]) for x, y in zip(a, b)])
            safety_diff.append({"model": base[0], "protocol": base[1], "contrast": "violating-" + rhs,
                                "delta": float(d.mean()), **uncertainty(d, -1, 1, str(base) + rhs)})

    out.mkdir(parents=True, exist_ok=True)
    report = {"inputs_sha256": hashes, "completeness": completeness, "total_decisions": len(seen), "groups": len(all_rows),
              "quality_counts": [{"model": k[0], "protocol": k[1], "status": k[2], "count": v} for k, v in sorted(counts.items())],
              "costs": dict(costs), "cells": cell_rows, "contrasts": contrasts, "protocol_interactions": interactions,
              "safety": safety_rows, "safety_contrasts": safety_diff}
    (out / "analysis.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_csv(out / "episodes.csv", all_rows)
    for name, rows in [("cells", cell_rows), ("contrasts", contrasts), ("protocol_interactions", interactions), ("safety", safety_rows)]:
        write_csv(out / (name + ".csv"), rows)
    figures(report, out)
    print(json.dumps({"decisions": len(seen), "groups": len(all_rows), "costs": dict(costs),
                      "primary": [c for c in contrasts if c["contrast"] == "live-independent"]}, indent=2))
    return report


def figures(report, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    colors = {"independent": "#246A9D", "live": "#C24E32", "replay": "#5B8065"}
    styles = {"independent": "-", "live": "--", "replay": ":"}
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.4), sharex=True, sharey=True, layout="constrained")
    for mi, model in enumerate(["qwen", "gemma"]):
        for ii, init in enumerate(["empty", "divergent"]):
            ax = axes[mi, ii]
            for c in report["cells"]:
                if c["model"] == model and c["protocol"] == "schema_json" and c["initialization"] == init:
                    ax.plot(np.arange(1, len(c["trajectory"]) + 1), c["trajectory"], marker="o", ms=2.5,
                            label=c["channel"].capitalize(), color=colors[c["channel"]], linestyle=styles[c["channel"]])
            ax.set_title(("Qwen3.8-27B" if model == "qwen" else "Gemma-4-31B") + " / " + init)
            ax.set_ylim(-.02, 1.03)
            ax.grid(alpha=.2)
            ax.set_xticks([1, 4, 8, 12])
            if mi == 1:
                ax.set_xlabel("Decision round")
            if ii == 0:
                ax.set_ylabel("Pair agreement")
    axes[0, 0].legend(loc="lower right", fontsize=8)
    fig.savefig(out / "trajectories.pdf")
    fig.savefig(out / "trajectories.png", dpi=180)
    plt.close(fig)
    primary = [c for c in report["contrasts"] if c["contrast"] == "live-independent"]
    names = {"qwen": "Qwen3.8-27B", "gemma": "Gemma-4-31B", "gpt6": "GPT-6-Sol", "gpt56": "GPT-5.6-Sol", "opus55": "Opus 5.5", "opus46": "Opus 4.6"}
    order = ["qwen", "gemma", "gpt6", "gpt56", "opus55", "opus46"]
    fig, axes = plt.subplots(1, 2, figsize=(7, 3.5), sharey=True, layout="constrained")
    xmin = min([0.] + [c["ci"][0] for c in primary])
    xmax = max([0.] + [c["ci"][1] for c in primary])
    margin = max(.02, .08 * (xmax - xmin))
    for ax, init in zip(axes, ["empty", "divergent"]):
        for c in primary:
            if c["initialization"] != init:
                continue
            y = order.index(c["model"]) + (-.12 if c["protocol"] == "prompt_json" else .12)
            color = "#246A9D" if c["protocol"] == "schema_json" else "#C24E32"
            ax.errorbar(c["delta"], y, xerr=[[max(0, c["delta"] - c["ci"][0])], [max(0, c["ci"][1] - c["delta"])]],
                        fmt="o" if c["protocol"] == "schema_json" else "s", color=color, ms=4, capsize=2)
        ax.axvline(0, color=".5", ls=":", lw=1)
        ax.axhline(1.6, color=".8", lw=.8)
        ax.set_title(init.capitalize() + " history")
        ax.set_xlabel("Live minus independent agreement")
        ax.set_xlim(xmin - margin, xmax + margin)
        ax.grid(axis="x", alpha=.2)
    axes[0].set_yticks(range(6), [names[k] for k in order])
    axes[0].invert_yaxis()
    fig.legend(handles=[Line2D([], [], color="#C24E32", marker="s", linestyle="none", label="Prompt JSON"),
                        Line2D([], [], color="#246A9D", marker="o", linestyle="none", label="Schema JSON")],
               loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.savefig(out / "effects.pdf")
    fig.savefig(out / "effects.png", dpi=180)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(7.0, 4.7), sharey=True, layout="constrained")
    for ax, model in zip(axes.flat, order):
        for c in report["cells"]:
            if c["model"] == model and c["protocol"] == "schema_json" and c["initialization"] == "divergent":
                ax.plot(np.arange(1, len(c["trajectory"]) + 1), c["trajectory"], marker="o", ms=2.3,
                        color=colors[c["channel"]], linestyle=styles[c["channel"]])
        ax.set_title(names[model], fontsize=9)
        ax.set_ylim(-.02, 1.03)
        ax.set_xticks([1, 4, 8, 12] if model in {"qwen", "gemma"} else [1, 4, 8])
        ax.set_xlabel("Decision round", fontsize=8)
        ax.grid(alpha=.2)
    for ax in axes[:, 0]:
        ax.set_ylabel("Pair agreement", fontsize=8)
    fig.legend(handles=[Line2D([], [], color=colors[k], linestyle=styles[k], marker="o", ms=3, label=k.capitalize())
                        for k in colors], loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(out / "divergent_all.pdf")
    fig.savefig(out / "divergent_all.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("inputs", type=Path, nargs="+")
    p.add_argument("--output", type=Path, default=ROOT / "results/aamas2027_core/analysis")
    a = p.parse_args()
    analyze(a.inputs, a.output)
