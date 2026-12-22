"""Фаза 1: 100 RTF -> CourtDocumentAgent (Ollama) -> .meta.json"""
import json
import traceback
from pathlib import Path
from openai import OpenAI
from extract_rtf import extract
from parse_markup import parse
from court_document_agent import CourtDocumentAgent

DB_ROOT = Path(r"C:\db")
STORAGE = Path("court_storage")
REPORT_DIR = Path("test_dataset")
REPORT_DIR.mkdir(exist_ok=True)
LOG = REPORT_DIR / "report_docs_100.jsonl"

doc_agent = CourtDocumentAgent(storage_dir=str(STORAGE))
doc_agent.client = OpenAI(api_key="ollama", base_url="http://localhost:11434/v1")
doc_agent.model = "qwen2.5:3b"


def main():
    files = sorted(DB_ROOT.rglob("*.rtf"))[:100]
    print(f"Фаза 1: RTF к обработке = {len(files)}")

    done = set()
    if LOG.exists():
        for line in LOG.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("ok"):
                    done.add(r["file"])
            except Exception:
                pass

    for i, rtf in enumerate(files, 1):
        if str(rtf) in done:
            print(f"[{i}/{len(files)}] skip (done)")
            continue
        rec = {"file": str(rtf), "ok": False}
        try:
            text, markup_text = extract(rtf)
            markup = parse(markup_text)
            doc_result = doc_agent.process(markup, str(rtf))
            rec["document_result"] = doc_result
            rec["ok"] = True
        except Exception as e:
            rec["error"] = f"{type(e).__name__}: {e}"
            rec["traceback"] = traceback.format_exc()

        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(files)}] ok={rec['ok']} {rtf.name[:60]}")

    print("Фаза 1 готова:", LOG)


if __name__ == "__main__":
    main()