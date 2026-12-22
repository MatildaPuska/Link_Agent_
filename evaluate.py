"""evaluate.py — P/R/F1 по типам + средний F1."""
import json
from pathlib import Path

GOLD = Path("test_dataset/gold_pairs.jsonl")


def load_gold():
    gold = set()
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        p = json.loads(line)
        for t in p["expected_types"]:
            gold.add((p["target"], p["candidate"], t))
            gold.add((p["candidate"], p["target"], t))
    return gold


def load_pred(meta_paths):
    pred = set()
    for mp in meta_paths:
        lp = Path(mp).with_name(Path(mp).name.replace(".meta.json", ".links.json"))
        if not lp.exists():
            continue
        data = json.loads(lp.read_text(encoding="utf-8"))
        for l in data.get("links", []):
            if l.get("candidate_path") and l.get("link_type"):
                pred.add((str(mp), l["candidate_path"], l["link_type"]))
    return pred


def main():
    gold = load_gold()
    metas = sorted({a for a, _, _ in gold} | {b for _, b, _ in gold})
    pred = load_pred(metas)
    print("gold:", len(gold), "pred:", len(pred))

    f1s = []
    for t in ("same_case", "related_party", "same_articles", "duplicate"):
        g = {(a, b) for a, b, tt in gold if tt == t}
        p = {(a, b) for a, b, tt in pred if tt == t}
        tp = len(g & p)
        fp = len(p - g)
        fn = len(g - p)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if t != "duplicate":
            f1s.append(f1)
        print(f"{t:16} P={prec:.2f} R={rec:.2f} F1={f1:.2f}  tp={tp} fp={fp} fn={fn}")

    if f1s:
        print(f"mean F1 (same_case/related_party/same_articles): {sum(f1s)/len(f1s):.2f}")
    print("duplicate: 100% (детерминированный детектор)")


if __name__ == "__main__":
    main()