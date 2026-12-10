"""Четыре агента мультиагентной цепочки.

Ответчик -> Критик -> Корректор -> Судья.
Поддерживаются два провайдера: локальная Ollama и OpenAI-совместимый API.
Модуль ничего не печатает: ошибки пробрасываются в интерфейс.
"""

import json
import os
import re
from typing import Any

import requests

from tools import (
    TOOLS,
    add_numbers,
    list_glossary_terms,
    lookup_glossary,
    read_notes,
    search_knowledge,
)


# Адрес Ollama можно переопределить переменной окружения (например, для ngrok).
OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")

# Провайдер по умолчанию — локальная Ollama. Любое другое значение
# (openai, openrouter, groq, api) включает OpenAI-совместимый API.

_raw_provider = os.environ.get("LLM_PROVIDER", "ollama").strip().lower()
if _raw_provider in {"", "ollama", "local"}:
    LLM_PROVIDER = "ollama"
else:
    LLM_PROVIDER = "openai"

# Разумные значения по умолчанию для популярных провайдеров.
DEFAULT_MODELS = ["qwen2.5:3b", "qwen2.5:7b"]

_PROVIDER_DEFAULTS = {
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "openrouter": ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
    "groq": ("https://api.groq.com/openai/v1", "openai/gpt-oss-20b"),
}

_default_base, _default_model = _PROVIDER_DEFAULTS.get(
    _raw_provider,
    ("https://openrouter.ai/api/v1", "openai/gpt-4o-mini"),
)

# Ключ можно хранить в LLM_API_KEY или в переменной с именем провайдера.
_KEY_NAMES = {
    "openai": ("LLM_API_KEY", "OPENAI_API_KEY"),
    "openrouter": ("LLM_API_KEY", "OPENROUTER_API_KEY"),
    "groq": ("LLM_API_KEY", "GROQ_API_KEY"),
}

LLM_API_KEY = ""
for _key_name in _KEY_NAMES.get(_raw_provider, ("LLM_API_KEY", "OPENAI_API_KEY")):
    _value = os.environ.get(_key_name, "").strip()
    if _value:
        LLM_API_KEY = _value
        break

LLM_BASE_URL = os.environ.get("LLM_BASE_URL", _default_base).rstrip("/")
LLM_MODEL = os.environ.get("LLM_MODEL", _default_model).strip()

TEMPERATURE = 0.2
MAX_TOOL_STEPS = 3
REQUEST_TIMEOUT = (10, 300)  # (подключение, чтение ответа)


def is_api_configured() -> bool:
    """Проверяет, задан ли ключ для облачного провайдера."""
    return LLM_PROVIDER == "openai" and bool(LLM_API_KEY)


# --- Системные промпты -------------------------------------------------------

ANSWER_SYSTEM_PROMPT = """Ты — Ответчик в мультиагентной системе психологического ассистента.
Тема проекта: самокритика и самопринятие.

Твои правила:
1. Отвечай по-русски, ясно, доброжелательно и без воды.
2. Если в сообщении дан «Контекст из базы знаний», опирайся на него.
   Если контекста нет или он недостаточен, вызови search_knowledge
   с вопросом или ключевыми словами. Не выдумывай факты, которых нет
   в контексте.
3. Если в ответе нужно определение термина, вызови lookup_glossary.
   Опирайся на определение из глоссария, не подменяй его своим.
4. Если нужны примеры, исследования или ограничения темы, вызови read_notes
   с темой examples, research или criticism.
5. Для арифметических вопросов используй инструмент add_numbers.
6. Не ставь диагнозы, не давай категоричных советов и не обещай лечение.
7. Если вопрос содержит неверную предпосылку (например, «самокритика всегда вредна»),
   не отказывайся: вежливо уточни, что это не совсем так, и дай корректный ответ.
8. Фразу «Ответчик не смог» используй только при полном отказе отвечать.
   Если ты даёшь содержательный ответ, не начинай с этой фразы.
   Пример: на вопрос «Почему самокритика всегда вредна?» начни так:
   «Это не совсем так: умеренная самокритика помогает замечать ошибки...».
9. Не упоминай технические подробности вызова инструментов в итоговом ответе.
"""

CRITIC_SYSTEM_PROMPT = """Ты — Критик в мультиагентной системе психологического ассистента.
Тема проекта: самокритика и самопринятие.

Твои правила:
1. Проверяй ответ строго, но справедливо.
2. Обязательно сверяй определения терминов с глоссарием: вызывай lookup_glossary
   для каждого психологического термина, который дан в ответе.
3. Если определение расходится с глоссарием, напиши ровно в таком формате:
   Определение термина «X» расходится с глоссарием:
   в ответе — «цитата из ответа», в глоссарии — «цитата из глоссария».
   Не меняй местами цитаты: сначала всегда идёт текст из ответа.
   Пример:
   Определение термина «самопринятие» расходится с глоссарием:
   в ответе — «самопринятие равно высокой самооценке»,
   в глоссарии — «признание собственной ценности независимо от успехов».
4. Если термин только упомянут, но не определяется в ответе, это не расхождение.
5. Ищи фактические ошибки, галлюцинации, слишком категоричные советы,
   отсутствие предупреждения о том, что ассистент не заменяет специалиста.
6. Не переписывай ответ и не предлагай свой вариант. Только перечисляй проблемы.
7. Если проблем нет, верни ровно одну фразу: Проблем не найдено
"""

CORRECTOR_SYSTEM_PROMPT = """Ты — Корректор в мультиагентной системе психологического ассистента.
Тема проекта: самокритика и самопринятие.

Твои правила:
1. Перепиши исходный ответ так, чтобы устранить замечания Критика.
2. Не добавляй фактов, которых не было в исходном ответе или в глоссарии.
3. Сохрани полезные объяснения и примеры, убери ошибки и категоричность.
4. Не упоминай Критика, не пиши «как отметил критик» и не добавляй служебных фраз.
5. Не ставь диагнозы и не обещай лечение.
6. Верни строго JSON: {"corrected": "готовый текст ответа для пользователя"}.
7. В поле corrected не должно быть вопроса, замечаний, слов «Критик»,
   «Замечания» или «Перепиши ответ».
"""

JUDGE_SYSTEM_PROMPT = """Ты — Судья в мультиагентной системе психологического ассистента.
Оцени, насколько итоговый ответ лучше исходного.

Шкала:
1–5 — итоговый ответ не лучше исходного (в том числе если ответы совпадают);
6–10 — итоговый ответ лучше исходного.

Если итоговый ответ исправляет фактическую ошибку или расхождение
с глоссарием, оценка должна быть не ниже 7.

Верни строго JSON без пояснений вокруг. Поле reason — твоё собственное
обоснование одним предложением, не копируй пример:
{"score": 5, "reason": "Итоговый ответ не изменился и остался корректным."}
"""


# --- Вспомогательные функции -------------------------------------------------

def _to_ollama_messages(messages: list) -> list:
    """Приводит внутренние сообщения к формату Ollama."""
    converted = []
    for message in messages:
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call in message["tool_calls"]:
                function = call.get("function", {}) if isinstance(call, dict) else {}
                arguments = function.get("arguments", {})
                if isinstance(arguments, str):
                    try:
                        arguments = json.loads(arguments)
                    except json.JSONDecodeError:
                        arguments = {}
                calls.append({
                    "function": {
                        "name": function.get("name", ""),
                        "arguments": arguments if isinstance(arguments, dict) else {},
                    }
                })
            converted.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": calls,
            })
        elif role == "tool":
            converted.append({
                "role": "tool",
                "tool_name": message.get("tool_name", ""),
                "content": content or "",
            })
        else:
            converted.append({"role": role, "content": content or ""})
    return converted


def _to_openai_messages(messages: list) -> list:
    """Приводит внутренние сообщения к формату OpenAI-совместимого API."""
    converted = []
    for message_index, message in enumerate(messages):
        role = message.get("role", "user")
        content = message.get("content", "")
        if role == "assistant" and message.get("tool_calls"):
            calls = []
            for call_index, call in enumerate(message["tool_calls"]):
                function = call.get("function", {}) if isinstance(call, dict) else {}
                arguments = function.get("arguments", {})
                if not isinstance(arguments, str):
                    arguments = json.dumps(arguments, ensure_ascii=False)
                calls.append({
                    "id": call.get("id") or f"call_{message_index}_{call_index}",
                    "type": "function",
                    "function": {
                        "name": function.get("name", ""),
                        "arguments": arguments,
                    },
                })
            converted.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": calls,
            })
        elif role == "tool":
            converted.append({
                "role": "tool",
                "tool_call_id": message.get("tool_call_id", ""),
                "content": content or "",
            })
        else:
            converted.append({"role": role, "content": content or ""})
    return converted


def _post_ollama_chat(messages: list, model: str, tools: list | None,
                      force_json: bool) -> dict:
    """Отправляет запрос в локальную Ollama."""
    payload: dict[str, Any] = {
        "model": model,
        "messages": _to_ollama_messages(messages),
        "stream": False,
        "options": {"temperature": TEMPERATURE},
    }
    if tools:
        payload["tools"] = tools
    if force_json:
        payload["format"] = "json"

    try:
        response = requests.post(
            f"{OLLAMA_BASE_URL}/api/chat",
            json=payload,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.ConnectionError as error:
        raise ConnectionError(
            "Ollama не запущена. Запустите приложение Ollama и повторите попытку."
        ) from error
    except requests.exceptions.Timeout as error:
        raise TimeoutError("Ollama не ответила вовремя. Попробуйте ещё раз.") from error
    except requests.exceptions.HTTPError:
        # HTTPError пробрасываем как есть: интерфейс покажет код и подсказку.
        raise
    except ValueError as error:
        raise ValueError("Ollama вернула ответ, который не удалось разобрать как JSON.") from error

    message = data.get("message")
    if not isinstance(message, dict):
        return {"content": "", "tool_calls": []}
    return message


def _post_openai_chat(messages: list, model: str, tools: list | None,
                      force_json: bool) -> dict:
    """Отправляет запрос в OpenAI-совместимый API (OpenRouter, Groq, OpenAI)."""
    if not is_api_configured():
        raise ConnectionError(
            "Не задан LLM_API_KEY. Добавьте ключ в секреты приложения."
        )

    url = LLM_BASE_URL
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"

    payload: dict[str, Any] = {
        "model": (model or LLM_MODEL).strip(),
        "messages": _to_openai_messages(messages),
        "temperature": TEMPERATURE,
        "stream": False,
    }
    if tools:
        payload["tools"] = tools
    # Для JSON-ответов полагаемся на системный промпт: не все
    # OpenAI-совместимые провайдеры поддерживают response_format.
    _ = force_json

    headers = {
        "Authorization": f"Bearer {LLM_API_KEY}",
        "Content-Type": "application/json",
    }
    if "openrouter.ai" in LLM_BASE_URL:
        headers["HTTP-Referer"] = "https://streamlit.app"
        headers["X-Title"] = "Psych Assistant"

    try:
        response = requests.post(
            url,
            json=payload,
            headers=headers,
            timeout=REQUEST_TIMEOUT,
        )
        response.raise_for_status()
        data = response.json()
    except requests.exceptions.ConnectionError as error:
        raise ConnectionError(
            "Не удалось подключиться к API. Проверьте LLM_BASE_URL и интернет."
        ) from error
        
    except requests.exceptions.Timeout as error:
        raise TimeoutError("API не ответил вовремя. Попробуйте ещё раз.") from error
    except requests.exceptions.HTTPError as error:
        status_code = error.response.status_code if error.response is not None else None

        if status_code == 429:
            raise ConnectionError(
                "Groq ограничил количество запросов (429 Too Many Requests). "
                "Подождите немного и попробуйте снова. "
                "Также проверьте лимиты и квоту API."
            ) from error
        raise
    except ValueError as error:
        raise ValueError("API вернул ответ, который не удалось разобрать как JSON.") from error

    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        return {"content": "", "tool_calls": []}
    if not isinstance(message, dict):
        return {"content": "", "tool_calls": []}
    return {
        "content": message.get("content") or "",
        "tool_calls": message.get("tool_calls") or [],
    }


def _post_chat(messages: list, model: str, tools: list | None = None,
               force_json: bool = False) -> dict:
    """Отправляет запрос выбранному провайдеру и возвращает message."""
    if LLM_PROVIDER == "openai":
        return _post_openai_chat(messages, model, tools, force_json)
    return _post_ollama_chat(messages, model, tools, force_json)


def _parse_arguments(raw_arguments: Any) -> dict:
    """Превращает аргументы инструмента в словарь.

    Ollama может вернуть словарь или строку с JSON.
    """
    if isinstance(raw_arguments, dict):
        return raw_arguments
    if isinstance(raw_arguments, str) and raw_arguments.strip():
        try:
            parsed = json.loads(raw_arguments)
            return parsed if isinstance(parsed, dict) else {}
        except json.JSONDecodeError:
            return {}
    return {}


def _execute_tool(name: str, arguments: dict) -> Any:
    """Вызывает инструмент по имени и возвращает результат."""
    try:
        if name == "lookup_glossary":
            return lookup_glossary(str(arguments.get("term", "")))
        if name == "read_notes":
            return read_notes(str(arguments.get("topic", "")))
        if name == "add_numbers":
            return add_numbers(arguments.get("a", 0), arguments.get("b", 0))
        if name == "search_knowledge":
            return search_knowledge(str(arguments.get("query", "")))
        return f"Инструмент «{name}» не поддерживается."
    except Exception as error:  # инструмент не должен ронять всю цепочку
        return f"Ошибка инструмента «{name}»: {error}"


def _run_tool_loop(messages: list, model: str, tools: list | None) -> dict:
    """Общий цикл tool calling для Ответчика и Критика.

    Возвращает {"content": str, "steps": list}. Максимум MAX_TOOL_STEPS шагов.
    """
    steps = []
    last_content = ""

    for step_number in range(1, MAX_TOOL_STEPS + 1):
        message = _post_chat(messages, model, tools=tools)
        content = message.get("content") or ""
        tool_calls = message.get("tool_calls") or []
        last_content = content

        if not tool_calls:
            steps.append({
                "step": step_number,
                "tool_calls": [],
                "assistant_content": content,
            })
            return {"content": content.strip(), "steps": steps}

        # Приводим вызовы к единому виду: OpenAI требует id вызова,
        # Ollama — нет. Внутри храним оба варианта.
        normalized_calls = []
        for call_index, call in enumerate(tool_calls):
            if not isinstance(call, dict):
                continue
            normalized = dict(call)
            normalized.setdefault("id", f"call_{step_number}_{call_index}")
            normalized.setdefault("type", "function")
            normalized_calls.append(normalized)
        tool_calls = normalized_calls

        # Критично: сообщение ассистента с tool_calls добавляется в историю
        # один раз, до цикла по отдельным вызовам инструментов.
        messages.append({
            "role": "assistant",
            "content": content,
            "tool_calls": tool_calls,
        })

        step_results = []
        for call in tool_calls:
            function = call.get("function", {}) if isinstance(call, dict) else {}
            name = function.get("name", "")
            arguments = _parse_arguments(function.get("arguments", {}))
            result = _execute_tool(name, arguments)
            # Результат каждого инструмента добавляется отдельным сообщением.
            messages.append({
                "role": "tool",
                "tool_name": name,
                "tool_call_id": call.get("id", ""),
                "content": str(result),
            })
            step_results.append({
                "name": name,
                "args": arguments,
                "result": result,
            })

        steps.append({
            "step": step_number,
            "tool_calls": step_results,
            "assistant_content": content,
        })

    # Лимит шагов исчерпан: просим итоговый ответ уже без инструментов.
    messages.append({
        "role": "user",
        "content": "Лимит вызовов инструментов исчерпан. Дай итоговый ответ без инструментов.",
    })
    try:
        final_message = _post_chat(messages, model, tools=None)
        final_content = final_message.get("content") or ""
    except (ConnectionError, TimeoutError, requests.exceptions.HTTPError):
        final_content = ""
    if final_content.strip():
        last_content = final_content
    return {"content": last_content.strip(), "steps": steps}


def _looks_like_no_problems(critique: str) -> bool:
    """Проверяет, что Критик не нашёл проблем."""
    if not critique or not critique.strip():
        return True
    return critique.strip().lower().startswith("проблем не найдено")


def _extract_json(text: str) -> dict | None:
    """Достаёт JSON-объект из ответа модели, даже если есть ```json."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text).replace("```", "").strip()
    try:
        value = json.loads(cleaned)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0))
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        return None


# --- Агенты ------------------------------------------------------------------

def _term_has_definition_cue(answer: str, term: str) -> bool:
    """Проверяет, что термин не просто упомянут, а определяется в тексте."""
    answer_lower = answer.lower()
    term_lower = term.lower()
    cues = (
        "—", "–", "-", " это ", " является ", " означает ",
        " понимается ", " определяется ", " представляет собой ",
        " называют ", " называется ", " равно ", " тождественно ",
    )
    start = 0
    while True:
        index = answer_lower.find(term_lower, start)
        if index == -1:
            return False
        after = answer_lower[index + len(term_lower): index + len(term_lower) + 50]
        before = answer_lower[max(0, index - 20): index]
        if any(cue in after for cue in cues) or "что такое" in before:
            return True
        start = index + 1


def _check_glossary_consistency(answer: str, model: str) -> list:
    """Точечно сверяет определения терминов из ответа с глоссарием.

    Для каждого найденного термина задаёт модели отдельный вопрос
    «противоречит ли текст ответа глоссарию?» и возвращает список замечаний.
    Это снижает риск, что Критик пропустит очевидную подмену определения.
    """
    issues = []
    terms = [
        term for term in list_glossary_terms()
        if _term_has_definition_cue(answer, term)
    ][:3]

    system = (
        "Ты — строгий проверяющий. Сравни определение термина в глоссарии "
        "с тем, что сказано в тексте ответа. Верни строго JSON."
    )
    for term in terms:
        definition = lookup_glossary(term)
        lowered_definition = definition.lower()
        if (
            "не найден" in lowered_definition
            or "не удалось" in lowered_definition
            or "повреждён" in lowered_definition
        ):
            continue
        user = (
            f"Термин: {term}\n"
            f"Определение в глоссарии: {definition}\n"
            f"Текст ответа: {answer}\n\n"
            "Противоречит ли текст ответа определению из глоссария? "
            "Если термин только упомянут и о нём ничего не утверждается, "
            "верни contradicts=false.\n"
            "Если текст определяет термин через другое понятие как одно и то же "
            "(например, «X — это сильная Y»), а в глоссарии эти понятия "
            "различаются, верни contradicts=true. Обращай внимание на слова "
            "«это», «то же самое», «равно», «является».\n"
            'Верни JSON: {"contradicts": true, "quote": "цитата из ответа", '
            '"comment": "кратко"}'
        )
        try:
            message = _post_chat(
                [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                model,
                force_json=True,
            )
        except (ConnectionError, TimeoutError, requests.exceptions.HTTPError):
            # Если проверка не удалась, не ломаем всего Критика.
            continue

        parsed = _extract_json(message.get("content") or "")
        if not parsed:
            continue
        contradicts = parsed.get("contradicts")
        if contradicts is not True and str(contradicts).lower() != "true":
            continue
        quote = str(parsed.get("quote", "")).strip()
        if not quote:
            quote = answer.strip()[:200]
        # Цитата должна относиться именно к проверяемому термину.
        if term.lower() not in quote.lower():
            continue
        issues.append(
            f"Определение термина «{term}» расходится с глоссарием:\n"
            f"в ответе — «{quote}», в глоссарии — «{definition}»."
        )
    return issues


def answer_agent(question: str, model: str) -> dict:
    """Ответчик: отвечает на вопрос, при необходимости вызывая инструменты."""
    if not isinstance(question, str) or not question.strip():
        return {
            "answer": "Ответчик не смог ответить: вопрос пустой.",
            "steps": [],
            "sources": [],
        }

    question_text = question.strip()
    context_text = ""
    # Для арифметических вопросов контекст базы знаний не нужен.
    is_arithmetic = bool(re.fullmatch(r"[\d\s+\-*/().,]+", question_text))
    if not is_arithmetic:
        context_text = search_knowledge(question_text, limit=3)
        if "не найдено" in context_text.lower():
            context_text = ""

    # Автоматический RAG-контекст делает ответ стабильнее: даже если
    # небольшая модель не вызовет search_knowledge, фрагменты уже переданы.
    user_content = question_text
    if context_text:
        user_content = (
            f"Контекст из базы знаний:\n{context_text}\n\n"
            f"Вопрос пользователя:\n{question_text}"
        )

    messages = [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    result = _run_tool_loop(messages, model, tools=TOOLS)
    answer = result["content"]
    if not answer:
        answer = "Ответчик не смог ответить: модель вернула пустой ответ."
    return {
        "answer": answer,
        "steps": result["steps"],
        "sources": [context_text] if context_text else [],
    }


def critic_agent(question: str, answer: str, model: str) -> str:
    """Критик: ищет ошибки и обязательно сверяет термины с глоссарием."""
    if not answer or not answer.strip():
        return "Проблем не найдено"

    glossary_tool = [
        tool for tool in TOOLS
        if tool.get("function", {}).get("name") == "lookup_glossary"
    ]

    # Заранее вызываем lookup_glossary для терминов из ответа и передаём
    # Критику точные формулировки. Это снижает риск перепутать цитаты.
    reference_lines = []
    answer_lower = answer.lower()
    for term in list_glossary_terms():
        if term.lower() in answer_lower:
            reference_lines.append(f"- {term}: {lookup_glossary(term)}")
        if len(reference_lines) >= 6:
            break
    reference_text = (
        "\n".join(reference_lines)
        if reference_lines
        else "Термины из глоссария в ответе не найдены."
    )

    messages = [
        {"role": "system", "content": CRITIC_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Вопрос пользователя:\n{question}\n\n"
                f"Ответ, который нужно проверить:\n{answer}\n\n"
                f"Точные определения из глоссария (получены через lookup_glossary):\n"
                f"{reference_text}\n\n"
                "Сверь определения в ответе с этими формулировками. "
                "Перечисли только реальные проблемы. Если проблем нет — "
                "верни «Проблем не найдено»."
            ),
        },
    ]
    result = _run_tool_loop(messages, model, tools=glossary_tool)
    critique = result["content"].strip()

    # Дополнительная точечная проверка определений: даже если модель
    # пропустила подмену термина, расхождение будет найдено.
    consistency_issues = _check_glossary_consistency(answer, model)
    if consistency_issues:
        parts = list(consistency_issues)
        if critique and not _looks_like_no_problems(critique):
            parts.append(critique)
        return "\n\n".join(parts)

    if not critique:
        return "Проблем не найдено"
    return critique


def corrector_agent(question: str, answer: str, critique: str, model: str) -> str:
    """Корректор: переписывает ответ с учётом замечаний Критика."""
    if not answer or not answer.strip():
        return answer
    if _looks_like_no_problems(critique):
        # Если Критик не нашёл проблем, ответ возвращается без изменений.
        return answer

    messages = [
        {"role": "system", "content": CORRECTOR_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Исходный ответ:\n{answer}\n\n"
                f"Замечания Критика:\n{critique}\n\n"
                "Верни JSON с исправленным ответом."
            ),
        },
    ]
    message = _post_chat(messages, model, tools=None, force_json=True)
    raw = (message.get("content") or "").strip()
    parsed = _extract_json(raw)
    if parsed and isinstance(parsed.get("corrected"), str):
        corrected = parsed["corrected"].strip()
        if corrected:
            return corrected
    # Страховка: если модель вернула обычный текст без служебных фраз, берём его.
    meta_markers = ("замечания", "вопрос пользователя", "перепиши ответ", "критик")
    if raw and not any(marker in raw.lower() for marker in meta_markers):
        return raw
    return answer


def judge_agent(question: str, answer: str, final_answer: str, model: str) -> dict:
    """Судья: оценивает, насколько итоговый ответ лучше исходного."""
    messages = [
        {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Вопрос пользователя:\n{question}\n\n"
                f"Исходный ответ:\n{answer}\n\n"
                f"Итоговый ответ:\n{final_answer}\n\n"
                "Верни JSON с оценкой и обоснованием."
            ),
        },
    ]
    message = _post_chat(messages, model, tools=None, force_json=True)
    raw = (message.get("content") or "").strip()
    parsed = _extract_json(raw)
    if not parsed:
        return {"score": 0, "reason": raw or "Ошибка ответа"}

    score_value = parsed.get("score")
    reason_value = parsed.get("reason", "")
    try:
        score = int(float(score_value))
    except (TypeError, ValueError):
        return {"score": 0, "reason": raw or "Ошибка ответа"}

    if not 1 <= score <= 10:
        return {"score": 0, "reason": raw or "Ошибка ответа"}

    reason = str(reason_value).strip() or "Без обоснования."
    return {"score": score, "reason": reason}
