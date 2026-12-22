"""Фаза 2: .meta.json -> CourtLinkAgent (transformers 3B fp16) -> .links.json.
Батчи по 10 файлов с паузой 2–3 мин (снижение нагрузки на GPU/драйвер)."""
import json
import time
import traceback
from pathlib import Path
from court_link_agent_v7 import CourtLinkAgent

STORAGE = Path("court_storage")
REPORT_DIR = Path("test_dataset")
LOG_DOCS = REPORT_DIR / "report_docs_100.jsonl"
LOG_LINKS = REPORT_DIR / "report_links_100.jsonl"

BATCH_SIZE = 10
BATCH_PAUSE = 60 # сек между батчами

link_agent = CourtLinkAgent(
    storage_dir=str(STORAGE),
    delete_duplicates=False,
    model="Qwen/Qwen2.5-3B-Instruct",
)


def main():
    if not LOG_DOCS.exists():
        print("Нет report_docs_100.jsonl — сначала запусти phase1_docs.py")
        return

    rows = [json.loads(l) for l in LOG_DOCS.read_text(encoding="utf-8").splitlines() if l.strip()]
    rows = [r for r in rows if r.get("ok")]
    print(f"Фаза 2: meta к обработке = {len(rows)}")

    done = set()
    if LOG_LINKS.exists():
        for line in LOG_LINKS.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
                if r.get("ok"):
                    done.add(r["meta_path"])
            except Exception:
                pass

    pending = [r for r in rows if r["document_result"]["meta_path"] not in done]
    print(f"pending: {len(pending)}")

    for batch_idx in range(0, len(pending), BATCH_SIZE):
        batch = pending[batch_idx:batch_idx + BATCH_SIZE]
        print(f"\n--- батч {batch_idx//BATCH_SIZE + 1}: {len(batch)} файлов ---")
        for j, r in enumerate(batch, 1):
            meta_path = r["document_result"]["meta_path"]
            rec = {"meta_path": meta_path, "ok": False}
            try:
                lr = link_agent.process(meta_path)
                rec["link_result"] = lr
                rec["ok"] = True
            except Exception as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                rec["traceback"] = traceback.format_exc()

            with open(LOG_LINKS, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"[{batch_idx + j}/{len(pending)}] ok={rec['ok']} links={rec.get('link_result',{}).get('links')}")

        if batch_idx + BATCH_SIZE < len(pending):
            print(f"пауза {BATCH_PAUSE} сек...")
            time.sleep(BATCH_PAUSE)

    print("Фаза 2 готова:", LOG_LINKS)


if __name__ == "__main__":
    main()