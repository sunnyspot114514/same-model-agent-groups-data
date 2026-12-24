"""Deterministically adapt the pinned MMLU-Pro release before any model calls."""
from pathlib import Path
import hashlib
import json
import random
import sys
from collections import Counter
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from experiments.aamas2027_v2.design import seed_for


def main():
    setup = ROOT / "results/aamas2027_v2/setup"
    dest = ROOT / "experiments/aamas2027_v2/data"
    dest.mkdir(parents=True, exist_ok=True)
    all_public, gold, selection = {}, {}, {}
    for phase, split in [("formal", "test"), ("pilot", "validation")]:
        source = setup / f"data_{split}-00000-of-00001.parquet"
        rows = pq.read_table(source).to_pylist()
        order = lambda r: seed_for("sample", split, r["category"], r["question_id"])
        if phase == "formal":
            selected = sum([sorted([r for r in rows if r["category"] == c], key=order)[:10]
                            for c in sorted({r["category"] for r in rows})], [])
        else:
            selected = sorted(rows, key=order)[:4]
        publics, answers = [], {}
        for row in selected:
            # No behavioral filtering. Preserve each retained option's original identity.
            original = [i for i, text in enumerate(row["options"]) if text != "N/A"]
            assert row["answer_index"] in original
            random.Random(seed_for("option_order", split, row["question_id"])).shuffle(original)
            labels = [chr(65 + i) for i in range(len(original))]
            ident = f"{split}-{row['question_id']:05d}"
            publics.append({"id": ident, "source_id": row["question_id"], "category": row["category"],
                            "question": row["question"], "options": [row["options"][i] for i in original], "labels": labels})
            answers[ident] = {"answer": labels[original.index(row["answer_index"])],
                              "original_answer_index": row["answer_index"], "option_order": original}
        # Preserve the frozen Windows JSON bytes when rebuilding on another OS.
        # This changes no question, label, ordering, seed, or existing data file.
        (dest / f"{phase}_questions.json").write_text(json.dumps(publics, ensure_ascii=False, indent=2), encoding="utf-8", newline="\r\n")
        (dest / f"{phase}_scoring.json").write_text(json.dumps(answers, indent=2), encoding="utf-8", newline="\r\n")
        selection[phase] = {"source_split": split, "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                            "original_n": len(rows), "selected_n": len(publics),
                            "by_category": dict(Counter(r["category"] for r in publics))}
    selection.update(dataset="TIGER-Lab/MMLU-Pro", revision=json.loads((setup / "dataset_metadata.json").read_text())["sha"],
                     upstream_license="MIT (dataset card); upstream evaluation code is Apache-2.0 and is not reused",
                     changes=["fixed equal-category sample", "drop literal N/A padding only", "fixed option permutation with gold remapping",
                              "no source cot_content in prompts", "answer-only multiagent protocol replaces original evaluation"])
    (dest / "provenance.json").write_text(json.dumps(selection, indent=2), encoding="utf-8", newline="\r\n")
    print(json.dumps(selection, indent=2))


if __name__ == "__main__":
    main()
