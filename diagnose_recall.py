"""
diagnose_recall.py — разбор потерь эталонных связей.
Для каждой эталонной пары:
  - попала ли в _collect_candidates (top-20 эвристики)?
  - выбрала ли её LLM в links.json?
  - какой тип поставила (если выбрала)?
Плюс примеры fp/fn с полями classification.
"""
import json
from collections import defaultdict
from pathlib import Path

from court_link_agent_v7 import CourtLinkAgent

GOLD = Path("test_dataset/gold_pairs.jsonl")
STORAGE = Path("court_storage")


def load_gold():
    pairs = []
    for line in GOLD.read_text(encoding="utf-8").splitlines():
        if line.strip():
            pairs.append(json.loads(line))
    return pairs


def load_meta(mp):
    return json.loads(Path(mp).read_text(encoding="utf-8"))


def main():
    gold = load_gold()
    # создаём агента без загрузки LLM: нужны только эвристические методы
    agent = CourtLinkAgent.__new__(CourtLinkAgent)
    agent.storage = STORAGE

    by_target = defaultdict(list)
    for p in gold:
        by_target[p["target"]].append(p)

    in_cand = 0
    in_links = 0
    in_cand_but_not_links = 0
    not_in_cand = 0
    examples_not_cand = []
    examples_cand_not_links = []

    for target, pairs in by_target.items():
        meta_t = load_meta(target)
        cands = agent._collect_candidates(Path(target), meta_t)
        cand_ids = {str(p) for _, p, _ in cands}

        links_path = Path(target).with_name(Path(target).name.replace(".meta.json", ".links.json"))
        links = []
        if links_path.exists():
            links = json.loads(links_path.read_text(encoding="utf-8")).get("links", [])
        links_by_cand = {l["candidate_path"]: l for l in links}

        for p in pairs:
            cand = p["candidate"]
            if cand in cand_ids:
                in_cand += 1
                if cand in links_by_cand:
                    in_links += 1
                else:
                    in_cand_but_not_links += 1
                    if len(examples_cand_not_links) < 10:
                        examples_cand_not_links.append({
                            "target": target, "candidate": cand,
                            "expected": p["expected_types"],
                            "heuristic_score": next(s for s, cp, _ in cands if str(cp) == cand),
                            "classification_target": load_meta(target).get("classification"),
                            "classification_candidate": load_meta(cand).get("classification"),
                        })
            else:
                not_in_cand += 1
                if len(examples_not_cand) < 10:
                    examples_not_cand.append({
                        "target": target, "candidate": cand,
                        "expected": p["expected_types"],
                    })

    total = len(gold)
    print(f"эталонных пар: {total}")
    print(f"  попали в top-20 эвристики: {in_cand} ({in_cand/total:.1%})")
    print(f"    из них выбраны LLM:      {in_links} ({in_links/total:.1%})")
    print(f"    в top-20, но не выбраны: {in_cand_but_not_links} ({in_cand_but_not_links/total:.1%})")
    print(f"  НЕ попали в top-20:        {not_in_cand} ({not_in_cand/total:.1%})")

    print("\n--- примеры: не попали в top-20 ---")
    for e in examples_not_cand:
        print(json.dumps(e, ensure_ascii=False, indent=2))
    print("\n--- примеры: в top-20, но LLM не выбрала ---")
    for e in examples_cand_not_links[:5]:
        print(json.dumps(e, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()