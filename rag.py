"""Лёгкий RAG: поиск по локальной базе знаний без внешних зависимостей.

База знаний — это data/chunks.jsonl. Для 18 фрагментов достаточно
TF-IDF-подобного поиска по словам. Внешняя векторная база не нужна:
проект должен одинаково работать локально и на Streamlit Community Cloud.
"""

import json
import math
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CHUNKS_PATH = DATA_DIR / "chunks.jsonl"
SOURCE_PATH = DATA_DIR / "source.txt"

# Служебные слова, которые не помогают отличить один фрагмент от другого.
STOPWORDS = {
    "а", "без", "более", "бы", "был", "была", "были", "было", "быть",
    "в", "вам", "вас", "весь", "во", "вот", "все", "всего", "всех",
    "вы", "где", "да", "даже", "для", "до", "его", "ее", "если", "есть",
    "еще", "же", "за", "здесь", "и", "из", "или", "им", "их", "к",
    "как", "какая", "какие", "каким", "каких", "ко", "когда", "кто",
    "ли", "мне", "может", "можно", "мы", "на", "над", "надо", "наш",
    "не", "него", "нее", "нет", "ни", "но", "ну", "о", "об", "однако",
    "он", "она", "они", "оно", "от", "по", "под", "при", "про", "с",
    "сам", "свои", "свой", "себе", "так", "такая", "такие", "такой",
    "там", "те", "тем", "то", "того", "тоже", "той", "только", "том",
    "ты", "у", "уже", "что", "чтобы", "эта", "эти", "это", "этот", "я",
}

# Кэш, чтобы не перечитывать и не пересчитывать базу на каждый запрос.
_CHUNKS_CACHE = None
_INDEX_CACHE = None


def _normalize(text: str) -> str:
    """Приводит текст к нижнему регистру и заменяет ё на е."""
    return str(text).lower().replace("ё", "е")


def _stem(word: str) -> str:
    """Очень простое усечение окончаний для русского языка.

    Полноценная лемматизация здесь не нужна: база небольшая, а грубое
    усечение уже помогает сопоставить «самопринятие» и «самопринятия».
    """
    if len(word) >= 6:
        return word[:6]
    if len(word) >= 4:
        return word[:3]
    return word


def _tokens(text: str) -> list:
    """Разбивает текст на нормализованные значимые слова."""
    words = re.findall(r"[а-яa-z0-9]+", _normalize(text))
    return [
        _stem(word)
        for word in words
        if len(word) >= 3 and word not in STOPWORDS
    ]


def _load_chunks() -> list:
    """Читает chunks.jsonl и кэширует результат."""
    global _CHUNKS_CACHE
    if _CHUNKS_CACHE is not None:
        return _CHUNKS_CACHE

    chunks = []
    try:
        with CHUNKS_PATH.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                text = str(item.get("text", "")).strip()
                if not text:
                    continue
                chunks.append({
                    "id": str(item.get("id", f"chunk-{len(chunks) + 1:03d}")),
                    "text": text,
                    "source": str(item.get("source", "source.txt")),
                })
    except (FileNotFoundError, OSError):
        chunks = []

    if not chunks:
        # Страховка: если chunks.jsonl потерялся, используем source.txt.
        try:
            text = SOURCE_PATH.read_text(encoding="utf-8").strip()
        except (FileNotFoundError, OSError):
            text = ""
        if text:
            chunks = [{"id": "source-001", "text": text, "source": "source.txt"}]

    _CHUNKS_CACHE = chunks
    return chunks


def _build_index() -> tuple:
    """Строит обратный индекс и IDF по фрагментам базы знаний."""
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE

    chunks = _load_chunks()
    document_tokens = [set(_tokens(chunk["text"])) for chunk in chunks]
    frequency = Counter()
    for tokens in document_tokens:
        frequency.update(tokens)

    total = len(chunks)
    idf = {
        token: math.log((total + 1) / (count + 1)) + 1
        for token, count in frequency.items()
    }
    _INDEX_CACHE = (chunks, document_tokens, idf)
    return _INDEX_CACHE


def reload_knowledge() -> int:
    """Сбрасывает кэш базы знаний и возвращает число фрагментов."""
    global _CHUNKS_CACHE, _INDEX_CACHE
    _CHUNKS_CACHE = None
    _INDEX_CACHE = None
    return len(_load_chunks())


def get_chunk_count() -> int:
    """Возвращает число фрагментов в базе знаний."""
    return len(_load_chunks())


def search_chunks(query: str, limit: int = 3) -> list:
    """Ищет наиболее релевантные фрагменты по запросу."""
    if not isinstance(query, str) or not query.strip():
        return []

    chunks, document_tokens, idf = _build_index()
    query_tokens = set(_tokens(query))
    if not query_tokens:
        return []

    normalized_query = _normalize(query).strip()
    scored = []
    for index, tokens in enumerate(document_tokens):
        overlap = query_tokens & tokens
        if not overlap:
            continue
        score = sum(idf.get(token, 1.0) for token in overlap)
        # Небольшой бонус за точное вхождение запроса в текст.
        if normalized_query and normalized_query in _normalize(chunks[index]["text"]):
            score += 2.0
        score = score / math.sqrt(len(tokens) + 1)
        scored.append((score, index))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    results = []
    for score, index in scored[: max(1, int(limit))]:
        chunk = chunks[index]
        results.append({
            "id": chunk["id"],
            "source": chunk["source"],
            "score": round(score, 3),
            "text": chunk["text"],
        })
    return results


def format_knowledge_results(results: list) -> str:
    """Превращает результаты поиска в текст для агента и интерфейса."""
    if not results:
        return "В базе знаний не найдено подходящих фрагментов."

    parts = []
    for item in results:
        snippet = item["text"].strip()
        if len(snippet) > 900:
            snippet = snippet[:900].rstrip() + "…"
        parts.append(
            f"[{item['id']}] Источник: {item['source']}\n{snippet}"
        )
    return "\n\n".join(parts)


def search_knowledge(query: str, limit: int = 3) -> str:
    """Инструмент для агента: возвращает найденные фрагменты текстом."""
    return format_knowledge_results(search_chunks(query, limit=limit))
