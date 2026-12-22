"""
CourtLinkAgent - строит связи между судебными документами в хранилище
CourtDocumentAgent и удаляет точные дубликаты.

Локальный LLM: transformers (LocalHFLLM), без внешних API.
"""

import hashlib
import json
import os
import tempfile
from datetime import date
from pathlib import Path
import re


class CourtLinkAgent:
    name = "court_link_agent"
    description = "Связи между судебными документами + удаление точных дубликатов"

    DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
    MAX_STEPS = 2
    TOP_K = 10
    MAX_CANDIDATES = 20
    MAX_EXCERPT = 600

    LINK_TYPES = [
        "duplicate", "same_case", "appeal_of", "related_party",
        "same_subject", "same_articles", "precedent", "other",
    ]

    # процессуальные статьи — не считаем связью
    PROCEDURAL_ARTICLES = (
        "117", "184", "2912", "2913", "2915", "2916", "2918", "29111",
        "71", "102", "333", "30.4", "389.17",
    )
    # мусорные участники
    JUNK_PARTY = {
        "не установлено", "не установлено автоматически", "не указано",
        "не указано в документе", "суд", "рф", "российской федерации",
        "общество с ограниченной ответственностью",
    }

    SYSTEM_PROMPT = (
        "Ты - агент анализа связей между судебными документами. Тебе дают JSON "
        "целевого документа и список кандидатов. Верни ТОЛЬКО один JSON-объект: "
        "{\"links\": [{\"candidate_id\": \"...\", \"link_type\": \"...\", "
        "\"score\": 0.0..1.0, \"reason\": \"...\"}]}.\n"
        "Правила:\n"
        "- Не более 10 кандидатов.\n"
        "- link_type из списка: " + ", ".join(LINK_TYPES) + ".\n"
        "- duplicate не ставь.\n"
        "- same_case — только при точном совпадении номера дела (все цифры и буквы).\n"
        "- related_party — при совпадении уникального участника (не ФИО1/ФИО2).\n"
        "- same_articles — при совпадении номера содержательной статьи (не 117, 184, 2912, 2915, 2916, 2918, 29111, 71, 102, 333).\n"
        "- Ничего не выдумывай. Если связей нет — {\"links\": []}.\n"
        "- Без markdown и пояснений."
    )

    def __init__(self, storage_dir="court_storage", llm=None, model=None,
                 delete_duplicates=True):
        from local_llm import LocalHFLLM
        self.storage = Path(storage_dir)
        self.delete_duplicates = delete_duplicates
        self.model = model or os.environ.get("LLM_MODEL", self.DEFAULT_MODEL)
        self.llm = llm or LocalHFLLM(self.model)

    # ---------- интерфейс ----------
    def process(self, meta_path) -> dict:
        meta_path = Path(meta_path)
        target = self._load_meta(meta_path)
        stem = meta_path.name.replace(".meta.json", "")
        links_path = meta_path.with_name(f"{stem}.links.json")

        if links_path.exists():
            return {"status": "skipped", "links_path": str(links_path)}

        dup = self._find_exact_duplicate(meta_path, target)
        if dup:
            result = {"status": "duplicate_found", "duplicate_of": str(dup)}
            if self.delete_duplicates:
                self._delete_document(meta_path, target)
                result["deleted"] = True
            self._write_links(links_path, target, [{
                "candidate_id": dup.name.replace(".meta.json", ""),
                "link_type": "duplicate", "score": 1.0,
                "reason": "точное совпадение sha256/ключевых полей",
                "candidate_path": str(dup),
            }])
            return result

        candidates = self._collect_candidates(meta_path, target)
        if not candidates:
            self._write_links(links_path, target, [])
            return {"status": "saved", "links_path": str(links_path), "links": 0}

        links = self._rank_with_llm(target, candidates)
        # фильтр: same_case только при точном пересечении case_numbers
        t_cases = {self._norm_case(c) for c in (self._classification(target).get("case_numbers") or [])}
        filtered = []
        for l in links:
            if l["link_type"] == "same_case":
                cand_meta = self._load_meta(Path(l["candidate_path"]))
                c_cases = {self._norm_case(c) for c in (self._classification(cand_meta).get("case_numbers") or [])}
                if not (t_cases & c_cases):
                    continue
            filtered.append(l)
        links = filtered
        self._write_links(links_path, target, links)
        return {"status": "saved", "links_path": str(links_path),
                "links": len(links), "candidates": len(candidates)}

    __call__ = process

    # ---------- метаданные ----------
    @staticmethod
    def _load_meta(meta_path: Path) -> dict:
        with open(meta_path, encoding="utf-8") as f:
            return json.load(f)

    @staticmethod
    def _classification(meta: dict) -> dict:
        return meta.get("classification") or meta.get("document") or {}

    def _iter_meta(self):
        for p in self.storage.rglob("*.meta.json"):
            try:
                yield p, self._load_meta(p)
            except Exception:
                continue

    # ---------- дубликаты ----------
    def _find_exact_duplicate(self, meta_path, target):
        t_cls = self._classification(target)
        sha = self._doc_sha256(meta_path)
        t_cases = tuple(t_cls.get("case_numbers") or [])
        t_date = t_cls.get("doc_date") or ""
        t_court = (t_cls.get("court") or "").strip().lower()

        for p, m in self._iter_meta():
            if p == meta_path:
                continue
            m_cls = self._classification(m)
            m_sha = self._doc_sha256(p)
            m_cases = tuple(m_cls.get("case_numbers") or [])
            m_date = m_cls.get("doc_date") or ""
            m_court = (m_cls.get("court") or "").strip().lower()

            same = (sha and m_sha == sha) or (
                t_cases and t_cases == m_cases and t_date == m_date and t_court == m_court)
            if not same:
                continue
            if m_date and t_date and t_date < m_date:
                return p
            if m_date and t_date and t_date > m_date:
                return None
            return p
        return None

    @staticmethod
    def _doc_sha256(meta_path: Path):
        stem = meta_path.name.replace(".meta.json", "")
        for c in meta_path.parent.glob(f"{stem}.*"):
            if c.name.endswith(".meta.json") or c.name.endswith(".links.json"):
                continue
            if c.is_file():
                h = hashlib.sha256()
                with open(c, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 20), b""):
                        h.update(chunk)
                return h.hexdigest()
        return None

    def _delete_document(self, meta_path: Path, meta: dict):
        stem = meta_path.name.replace(".meta.json", "")
        for c in meta_path.parent.glob(f"{stem}.*"):
            if c.name.endswith(".meta.json") or c.name.endswith(".links.json"):
                continue
            if c.is_file():
                c.unlink()
        meta_path.unlink()

    # ---------- кандидаты ----------
    def _collect_candidates(self, meta_path: Path, target: dict):
        t_cls = self._classification(target)
        t_parts = {
            self._party_name(p).lower()
            for p in (t_cls.get("participants") or [])
            if not self._is_junk_party(self._party_name(p))
        }
        t_arts = {
            self._article_number(a)
            for a in (t_cls.get("articles") or [])
            if not self._is_procedural_article(self._norm_article(a))
        }
        t_arts.discard("")
        t_cases = {self._norm_case(c) for c in (t_cls.get("case_numbers") or []) if str(c).strip()}
        t_court = (t_cls.get("court") or "").lower()
        t_date = self._parse_date(t_cls.get("doc_date"))

        scored = []
        for p, m in self._iter_meta():
            if p == meta_path:
                continue
            m_cls = self._classification(m)
            m_parts = {
                self._party_name(x).lower()
                for x in (m_cls.get("participants") or [])
                if not self._is_junk_party(self._party_name(x))
            }
            m_arts = {
                self._article_number(a)
                for a in (m_cls.get("articles") or [])
                if not self._is_procedural_article(self._norm_article(a))
            }
            m_arts.discard("")
            m_cases = {self._norm_case(c) for c in (m_cls.get("case_numbers") or []) if str(c).strip()}

            score = 0.0
            if t_cases & m_cases:
                score += 3.0
            if t_parts & m_parts:
                score += 2.0
            if t_arts & m_arts:
                score += 1.5

            if t_court and t_court == (m_cls.get("court") or "").lower():
                score += 0.7
            m_date = self._parse_date(m_cls.get("doc_date"))
            if t_date and m_date and abs((t_date - m_date).days) <= 365:
                score += 0.5

            strong = (t_cases & m_cases) or (t_parts & m_parts) or (t_arts & m_arts)
            if strong and score >= 1.5:
                scored.append((score, p, m))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:self.MAX_CANDIDATES]

    @staticmethod
    def _party_name(p):
        if isinstance(p, dict):
            return str(p.get("name") or "")
        return str(p or "")

    @classmethod
    def _is_junk_party(cls, name: str) -> bool:
        s = (name or "").strip().lower()
        if not s or len(s) < 4:
            return True
        if s in cls.JUNK_PARTY:
            return True
        if "не установлено" in s or "не указано" in s:
            return True
        if re.search(r"\bфио\s*\d+\b", s):
            return True
        return False

    @staticmethod
    def _norm_article(s: str) -> str:
        s = str(s).lower()
        s = re.sub(r"\s+", " ", s).strip(" ;,")
        return s

    @staticmethod
    def _article_number(s: str) -> str:
        """Номер статьи: '64 НК РФ' -> '64', '333.22' -> '33322'."""
        m = re.search(r"\d+(?:\.\d+)?", str(s))
        return m.group(0).replace(".", "") if m else ""

    @classmethod
    def _is_procedural_article(cls, s: str) -> bool:
        num = cls._article_number(s)
        if not num:
            return False
        return any(num == x.replace(".", "") for x in cls.PROCEDURAL_ARTICLES)

    @staticmethod
    def _norm_case(s: str) -> str:
        return re.sub(r"[^A-ZА-Я0-9/]", "", str(s).upper())

    @staticmethod
    def _parse_date(s):
        if not s:
            return None
        try:
            return date.fromisoformat(str(s))
        except Exception:
            return None

    # ---------- ранжирование ----------
    def _rank_with_llm(self, target: dict, candidates):
        from local_llm import extract_json

        def clean_parties(parts):
            out = []
            for p in (parts or []):
                name = self._party_name(p)
                if not self._is_junk_party(name):
                    out.append(name)
            return out[:10]

        def clean_articles(arts):
            out = []
            seen = set()
            for a in (arts or []):
                na = self._norm_article(a)
                if na and not self._is_procedural_article(na):
                    num = self._article_number(na)
                    if num and num not in seen:
                        seen.add(num)
                        out.append(num)
            return out[:10]

        cand_payload = []
        for score, p, m in candidates:
            c = self._classification(m)
            cand_payload.append({
                "candidate_id": p.name.replace(".meta.json", ""),
                "case_numbers": c.get("case_numbers"),
                "doc_date": c.get("doc_date"),
                "court": c.get("court"),
                "participants": clean_parties(c.get("participants")),
                "subject": (c.get("subject") or "")[:200],
                "articles": clean_articles(c.get("articles")),
                "outcome": c.get("outcome"),
                "heuristic_score": round(score, 2),
            })

        t_cls = self._classification(target)
        target_payload = {
            "case_numbers": t_cls.get("case_numbers"),
            "doc_date": t_cls.get("doc_date"),
            "court": t_cls.get("court"),
            "participants": clean_parties(t_cls.get("participants")),
            "subject": (t_cls.get("subject") or "")[:200],
            "articles": clean_articles(t_cls.get("articles")),
            "outcome": t_cls.get("outcome"),
        }

        user_text = (
            "Целевой документ:\n```json\n"
            + json.dumps(target_payload, ensure_ascii=False, indent=2)
            + "\n```\nКандидаты:\n```json\n"
            + json.dumps(cand_payload, ensure_ascii=False, indent=2)
            + "\n```"
        )

        for attempt in range(self.MAX_STEPS):
            try:
                raw = self.llm.chat_json(self.SYSTEM_PROMPT, user_text,
                                         temperature=0 if attempt == 0 else 0.3)
                data = json.loads(extract_json(raw))
                return self._validate_links(data, candidates)
            except Exception:
                continue
        return []

    def _validate_links(self, data: dict, candidates):
        by_id = {p.name.replace(".meta.json", ""): p for _, p, _ in candidates}
        links = []
        for item in (data.get("links") or [])[:self.TOP_K]:
            cid = item.get("candidate_id")
            if cid not in by_id:
                continue
            lt = item.get("link_type", "other")
            if lt == "duplicate":
                continue  # duplicate ставится только детерминированно
            if lt not in self.LINK_TYPES:
                lt = "other"
            score = item.get("score", 0.0)
            try:
                score = max(0.0, min(1.0, float(score)))
            except Exception:
                score = 0.0
            links.append({
                "candidate_id": cid, "link_type": lt, "score": score,
                "reason": (item.get("reason") or "")[:300],
                "candidate_path": str(by_id[cid]),
            })
        links.sort(key=lambda x: x["score"], reverse=True)
        return links[:self.TOP_K]

    # ---------- запись ----------
    @staticmethod
    def _write_links(path: Path, target: dict, links: list):
        t_cls = target.get("classification") or target.get("document") or {}
        payload = {
            "target": {
                "case_numbers": t_cls.get("case_numbers"),
                "doc_date": t_cls.get("doc_date"),
                "court": t_cls.get("court"),
            },
            "generated_by": "court_link_agent",
            "model": "local-hf",
            "links": links,
        }
        fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
        os.close(fd)
        try:
            Path(tmp).write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                 encoding="utf-8")
            os.replace(tmp, path)
        except Exception:
            if os.path.exists(tmp):
                os.unlink(tmp)
            raise


def main():
    import argparse
    ap = argparse.ArgumentParser(description="Связи между судебными документами")
    ap.add_argument("--meta", required=True, help="путь к .meta.json")
    ap.add_argument("--storage", default="court_storage", help="корневая папка хранилища")
    ap.add_argument("--model", default=CourtLinkAgent.DEFAULT_MODEL)
    ap.add_argument("--no-delete", action="store_true", help="не удалять дубликаты")
    args = ap.parse_args()
    agent = CourtLinkAgent(storage_dir=args.storage, model=args.model,
                           delete_duplicates=not args.no_delete)
    print(json.dumps(agent.process(args.meta), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()