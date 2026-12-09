"""Тесты инструментов, RAG, учебного режима и адаптеров API.

Запуск: python test_tools.py
Внешние библиотеки не нужны: используются обычные assert.
"""

import json

from agents import _to_ollama_messages, _to_openai_messages
from learning import build_quiz
from rag import search_chunks
from tools import (
    GLOSSARY_PATH,
    add_numbers,
    lookup_glossary,
    read_notes,
    search_knowledge,
)


def _load_glossary() -> dict:
    """Читает глоссарий напрямую, без импорта Streamlit-интерфейса."""
    with GLOSSARY_PATH.open("r", encoding="utf-8") as file:
        return json.load(file)


def test_lookup_existing_term():
    """Существующий термин возвращает определение, а не сообщение об ошибке."""
    result = lookup_glossary("самокритика")
    assert "оценочное отношение" in result.lower()
    assert "не найден" not in result.lower()


def test_lookup_missing_term():
    """Несуществующий термин возвращает сообщение «не найден»."""
    result = lookup_glossary("экзистенциальный квазар")
    assert "не найден" in result.lower()


def test_lookup_empty_term():
    """Пустая строка не ломает поиск и возвращает сообщение «не найден»."""
    result = lookup_glossary("   ")
    assert "не найден" in result.lower()


def test_read_existing_note():
    """Существующая заметка возвращает связный текст."""
    result = read_notes("definition")
    assert "самопринятие" in result.lower()
    assert "не найдено" not in result.lower()


def test_read_missing_note():
    """Несуществующая заметка возвращает сообщение «не найдено»."""
    result = read_notes("unknown_topic")
    assert "не найдено" in result.lower()


def test_add_numbers():
    """Проверка простой арифметики для tool calling."""
    assert add_numbers(2, 3) == 5


def test_search_knowledge_finds_topic():
    """RAG-поиск находит фрагмент про токсический стыд."""
    result = search_knowledge("токсический стыд")
    assert "не найдено" not in result.lower()
    assert "токсический стыд" in result.lower()
    assert "chunk-" in result.lower()


def test_search_knowledge_empty_query():
    """Пустой запрос не ломает RAG-поиск."""
    result = search_knowledge("   ")
    assert "не найдено" in result.lower()


def test_search_chunks_returns_scores():
    """RAG-поиск возвращает id, источник и положительный score."""
    results = search_chunks("токсический стыд", limit=3)
    assert 1 <= len(results) <= 3
    assert results[0]["id"].startswith("chunk-")
    assert results[0]["source"] == "source.txt"
    assert results[0]["score"] > 0


def test_quiz_has_four_options():
    """Мини-тест собирает вопросы с четырьмя вариантами и одним ответом."""
    quiz = build_quiz(_load_glossary(), count=4)
    assert len(quiz) == 4
    for question in quiz:
        assert len(question["options"]) == 4
        assert 0 <= question["correct"] < 4


def test_openai_message_conversion():
    """Адаптер API сохраняет id вызова и сериализует аргументы в JSON."""
    messages = [
        {"role": "user", "content": "вопрос"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search_knowledge",
                        "arguments": {"query": "стыд"},
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_name": "search_knowledge",
            "tool_call_id": "call_1",
            "content": "найдено",
        },
    ]
    converted = _to_openai_messages(messages)
    assert converted[1]["tool_calls"][0]["id"] == "call_1"
    assert isinstance(converted[1]["tool_calls"][0]["function"]["arguments"], str)
    assert converted[2]["tool_call_id"] == "call_1"


def test_ollama_message_conversion():
    """Адаптер Ollama передаёт аргументы словарём и имя инструмента."""
    messages = [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup_glossary",
                        "arguments": '{"term": "стыд"}',
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_name": "lookup_glossary",
            "tool_call_id": "call_1",
            "content": "определение",
        },
    ]
    converted = _to_ollama_messages(messages)
    assert converted[0]["tool_calls"][0]["function"]["arguments"] == {"term": "стыд"}
    assert converted[1]["tool_name"] == "lookup_glossary"


def main():
    """Последовательно запускает все тесты и печатает результат."""
    tests = [
        test_lookup_existing_term,
        test_lookup_missing_term,
        test_lookup_empty_term,
        test_read_existing_note,
        test_read_missing_note,
        test_add_numbers,
        test_search_knowledge_finds_topic,
        test_search_knowledge_empty_query,
        test_search_chunks_returns_scores,
        test_quiz_has_four_options,
        test_openai_message_conversion,
        test_ollama_message_conversion,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
            print(f"OK   {test.__name__}")
        except AssertionError:
            print(f"FAIL {test.__name__}")
    print(f"\nПройдено {passed} из {len(tests)} тестов.")
    if passed != len(tests):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
