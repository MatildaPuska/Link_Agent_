# Link_Agent_
# Агент связей судебных документов

Модуль ищет связи между судебными документами по метаданным (`classification`) и локальной LLM (Qwen2.5-3B через `transformers` или Ollama). Результат пишется в `<stem>.links.json`.

## Структура

- `court_storage/` — исходные обработанные документы и метаданные до/во время обработки (`.meta.json`, `.links.json`).
- `result/` — итоговые результаты прогона (`report_links_100.jsonl`, `gold_pairs.jsonl`, метрики).
- `check_one.py` — быстрая проверка одного файла: дубликат ли это, какие связи найдены, содержимое `.links.json`.
- `build_gold.py`, `evaluate.py`, `diagnose_recall.py` — эталон и оценка качества.

## Проверка одного файла (check)
<img width="1280" height="759" alt="image" src="https://github.com/user-attachments/assets/a9fb596d-9e53-4a6b-a227-1dafb54ce053" />
<img width="680" height="226" alt="image" src="https://github.com/user-attachments/assets/c5e7d282-01fe-4e69-a30c-da9d3abedbaf" /> - общая оценка по датасету

```powershell
python check_one.py "court_storage\Верховный суд РФ\Гражданские дела\Определение\Определение_305-ЭС26-11895.meta.json" --force

