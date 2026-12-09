"""Инструменты, которые вызывают агенты.

Все пути задаются относительно расположения этого файла, поэтому проект
работает и на локальном компьютере, и на Streamlit Community Cloud.
"""

import json
import re
from pathlib import Path

from rag import search_knowledge


# Корень проекта и пути к данным (относительные, без абсолютных адресов).
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
GLOSSARY_PATH = DATA_DIR / "glossary.json"
NOTES_DIR = DATA_DIR / "notes"


def _clean_term(term: str) -> str:
    """Приводит термин к виду, удобному для поиска."""
    if not isinstance(term, str):
        return ""
    # Убираем кавычки, лишние пробелы и знаки в конце.
    cleaned = term.strip().strip("«»\"'").strip().lower()
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.rstrip(".,;:!?")


def lookup_glossary(term: str) -> str:
    """Ищет определение термина в data/glossary.json.

    Возвращает определение или сообщение о том, что термин не найден.
    """
    cleaned = _clean_term(term)
    if not cleaned:
        return "Термин «» не найден в глоссарии."

    try:
        with GLOSSARY_PATH.open("r", encoding="utf-8") as file:
            glossary = json.load(file)
    except FileNotFoundError:
        return "Глоссарий не найден: data/glossary.json отсутствует."
    except json.JSONDecodeError:
        return "Глоссарий повреждён: data/glossary.json содержит невалидный JSON."
    except OSError:
        return "Не удалось прочитать data/glossary.json."

    if not isinstance(glossary, dict):
        return "Глоссарий повреждён: ожидался JSON-объект."

    # Сначала ищем точное совпадение без учёта регистра и кавычек.
    for key, value in glossary.items():
        if _clean_term(key) == cleaned:
            return str(value)

    return f"Термин «{term.strip()}» не найден в глоссарии."


def read_notes(topic: str) -> str:
    """Читает заметку data/notes/<topic>.txt.

    Возвращает текст заметки или сообщение о том, что заметка не найдена.
    """
    if not isinstance(topic, str):
        return "Заметок по теме «» не найдено."

    # Разрешаем только безопасное имя файла, чтобы нельзя было выйти из notes/.
    safe_topic = topic.strip().lower()
    if safe_topic.endswith(".txt"):
        safe_topic = safe_topic[:-4]
    if not safe_topic or not re.fullmatch(r"[a-z0-9_-]+", safe_topic):
        return f"Заметок по теме «{topic.strip()}» не найдено."

    note_path = NOTES_DIR / f"{safe_topic}.txt"
    try:
        return note_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return f"Заметок по теме «{topic.strip()}» не найдено."
    except OSError:
        return f"Не удалось прочитать заметку «{topic.strip()}»."


def list_glossary_terms() -> list:
    """Возвращает список терминов глоссария (для внутренней проверки Критика)."""
    try:
        with GLOSSARY_PATH.open("r", encoding="utf-8") as file:
            glossary = json.load(file)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []
    if not isinstance(glossary, dict):
        return []
    return [str(term) for term in glossary.keys()]


def add_numbers(a: float, b: float) -> float:
    """Складывает два числа. Нужна для проверки tool calling."""
    try:
        return float(a) + float(b)
    except (TypeError, ValueError) as error:
        raise ValueError("Оба аргумента должны быть числами.") from error


# Описания инструментов в формате JSON Schema (OpenAI-совместимый).
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "lookup_glossary",
            "description": "Ищет определение психологического термина в глоссарии проекта.",
            "parameters": {
                "type": "object",
                "required": ["term"],
                "properties": {
                    "term": {
                        "type": "string",
                        "description": "Термин, например «самокритика» или «катастрофизация»",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_notes",
            "description": "Читает тематическую заметку проекта по её короткому имени.",
            "parameters": {
                "type": "object",
                "required": ["topic"],
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Имя заметки без расширения: definition, examples, research или criticism",
                    }
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "add_numbers",
            "description": "Складывает два числа. Используется для проверки вызова инструментов.",
            "parameters": {
                "type": "object",
                "required": ["a", "b"],
                "properties": {
                    "a": {"type": "number", "description": "Первое слагаемое"},
                    "b": {"type": "number", "description": "Второе слагаемое"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_knowledge",
            "description": (
                "Ищет 2–3 релевантных фрагмента в базе знаний проекта. "
                "Используется для ответов по теме самокритики и самопринятия."
            ),
            "parameters": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Вопрос или ключевые слова для поиска по базе знаний",
                    }
                },
            },
        },
    },
]
