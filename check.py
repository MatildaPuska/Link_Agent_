"""
check.py — быстрая проверка CourtLinkAgent на одном .meta.json.

Использование:
    python check.py путь/к/файлу.meta.json

"""
import argparse
import json
from pathlib import Path

from court_link_agent_v7 import CourtLinkAgent


def main():
    ap = argparse.ArgumentParser(description="Проверка CourtLinkAgent на одном .meta.json")
    ap.add_argument("meta", help="путь к .meta.json")
    ap.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--storage", default="court_storage")
    ap.add_argument("--force", action="store_true", help="удалить старый links.json и пересчитать")
    args = ap.parse_args()

    meta_path = Path(args.meta)
    if not meta_path.exists():
        print("Файл не найден:", meta_path)
        return

    links_path = meta_path.with_name(meta_path.name.replace(".meta.json", ".links.json"))
    if args.force and links_path.exists():
        links_path.unlink()
        print("Старый links.json удалён:", links_path)

    agent = CourtLinkAgent(
        storage_dir=args.storage,
        delete_duplicates=False,      # на проверке не удаляем документ пока
        model=args.model,
    )

    print("Проверяем:", meta_path)
    print("Модель:", args.model)
    print("-" * 60)

    result = agent.process(meta_path)
    print("Результат агента:")
    print(json.dumps(result, ensure_ascii=False, indent=2))

    status = result.get("status")

    if status == "duplicate_found":
        dup = result.get("duplicate_of")
        print("\nЭТО ДУБЛИКАТ.")
        print("Дубликат файла:", dup)
        print("Документ НЕ удалён (delete_duplicates=False).")
        print("Связь duplicate записана в:", result.get("links_path"))
        return

    if status == "skipped":
        print("\nФайл уже обработан (links.json существует).")
        print("Путь:", result.get("links_path"))
        print("Используй --force, чтобы пересчитать.")
    else:
        print("\nДубликат НЕ найден.")
        print("Найдено связей:", result.get("links", 0))
        print("Кандидатов рассмотрено:", result.get("candidates", 0))

    if links_path.exists():
        print("\nСодержимое links.json:")
        print(links_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()