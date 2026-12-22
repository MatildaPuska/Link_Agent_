"""build_gold.py — эталон связей из classification (без LLM, без GPU)."""
import json
import re
from collections import defaultdict, Counter
from pathlib import Path

LOG_DOCS = Path("test_dataset/report_docs_100.jsonl")
OUT = Path("test_dataset/gold_pairs.jsonl")

PROCEDURAL = {"117", "184", "2912", "2913", "2915", "2916", "2918", "29111",
              "71", "102", "333", "30.4", "389.17"}


def norm_case(s):
    return re.sub(r"[^A-ZА-Я0-9/]", "", str(s).upper())


def norm_party(p):
    s = p.get("name") if isinstance(p, dict) else (p or "")
    s = str(s).lower()
    s = re.sub(r"[«»\"'„“”]", "", s)
    return re.sub(r"\s+", " ", s).strip()


def is_junk_party(s):
    if not s or len(s) < 4:
        return True
    if "не установлено" in s or "не указано" in s:
        return True
    if re.search(r"\bфио\s*\d+\b", s):
        return True
    if s in {"суд", "рф", "российской федерации",
             "общество с ограниченной ответственностью"}:
        return True
    return False


def article_num(s):
    m = re.search(r"\d+(?:\.\d+)?", str(s))
    return m.group(0).replace(".", "") if m else ""


def is_procedural(s):
    return article_num(s) in PROCEDURAL


def load_docs():
    rows = [json.loads(l) for l in LOG_DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("ok")]
    docs = []
    for r in rows:
        mp = Path(r["document_result"]["meta_path"])
        if not mp.exists():
            continue
        meta = json.loads(mp.read_text(encoding="utf-8"))
        cls = meta.get("classification") or meta.get("document") or {}
        docs.append({
            "meta_path": str(mp),
            "cases": sorted({norm_case(c) for c in (cls.get("case_numbers") or []) if str(c).strip()}),
            "parties": sorted({norm_party(p) for p in (cls.get("participants") or [])
                               if not is_junk_party(norm_party(p))}),
            "articles": sorted({article_num(a) for a in (cls.get("articles") or [])
                                if str(a).strip() and not is_procedural(a)}),
            "sha": (cls.get("sha256") or ""),
        })
    return docs


def main():
    docs = load_docs()
    n = len(docs)
    print("документов:", n)

    by_case, by_party, by_art = defaultdict(list), defaultdict(list), defaultdict(list)
    for i, d in enumerate(docs):
        for c in d["cases"]: by_case[c].append(i)
        for p in d["parties"]: by_party[p].append(i)
        for a in d["articles"]: by_art[a].append(i)

    rare_threshold = max(1, int(0.10 * n))
    pairs = {}

    def add(i, j, t, key):
        if i == j or docs[i]["meta_path"] == docs[j]["meta_path"]:
            return
        a, b = sorted((i, j))
        pairs.setdefault((a, b), {
            "target": docs[a]["meta_path"],
            "candidate": docs[b]["meta_path"],
            "expected_types": set(),
            "matched": {},
        })
        pairs[(a, b)]["expected_types"].add(t)
        pairs[(a, b)]["matched"].setdefault(t, []).append(key)

    for c, idx in by_case.items():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                add(idx[x], idx[y], "same_case", c)

    for p, idx in by_party.items():
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                add(idx[x], idx[y], "related_party", p)

    # same_articles: редкие статьи или >=2 общих
    pair_art_count = defaultdict(int)
    for a, idx in by_art.items():
        if len(idx) >= 2 and len(idx) <= rare_threshold:
            for x in range(len(idx)):
                for y in range(x + 1, len(idx)):
                    add(idx[x], idx[y], "same_articles", a)
        for x in range(len(idx)):
            for y in range(x + 1, len(idx)):
                i, j = sorted((idx[x], idx[y]))
                if i != j:
                    pair_art_count[(i, j)] += 1
    for (i, j), cnt in pair_art_count.items():
        if cnt >= 2:
            add(i, j, "same_articles", f"common_articles={cnt}")

    with open(OUT, "w", encoding="utf-8") as f:
        for p in pairs.values():
            p["expected_types"] = sorted(p["expected_types"])
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print("пар:", len(pairs), "->", OUT)
    c = Counter()
    for p in pairs.values():
        for t in p["expected_types"]:
            c[t] += 1
    print("по типам:", dict(c))


if __name__ == "__main__":
    main()