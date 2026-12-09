"""Streamlit-интерфейс мультиагентного ассистента.

Здесь только UI: данные загружаются из tools.py, агенты вызываются
через multi_agent_core.run_pipeline. Запуск: streamlit run app.py
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# set_page_config должен вызываться до остальных команд Streamlit.
st.set_page_config(page_title="Ассистент психолога", page_icon="🧠", layout="wide")


def _streamlit_secrets_available() -> bool:
    """Проверяет, есть ли локальный файл секретов или облачный запуск."""
    paths = (
        Path.home() / ".streamlit" / "secrets.toml",
        Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
        Path("/app/.streamlit/secrets.toml"),
    )
    if any(path.exists() for path in paths):
        return True
    # Streamlit Cloud и Hugging Face выставляют свои переменные окружения.
    return bool(
        os.environ.get("STREAMLIT_SHARING_MODE")
        or os.environ.get("IS_STREAMLIT_CLOUD")
        or os.environ.get("SPACE_ID")
        or os.environ.get("HF_SPACE_ID")
        or os.environ.get("HOME") == "/home/adminuser"
    )


def _apply_streamlit_secrets() -> None:
    """Переносит секреты Streamlit в переменные окружения до импорта агентов."""
    if not _streamlit_secrets_available():
        return
    keys = (
        "LLM_PROVIDER",
        "LLM_API_KEY",
        "OPENAI_API_KEY",
        "OPENROUTER_API_KEY",
        "GROQ_API_KEY",
        "LLM_BASE_URL",
        "LLM_MODEL",
        "OLLAMA_BASE_URL",
        "DEMO_MODE",
    )
    try:
        secrets = st.secrets
    except Exception:
        return
    for key in keys:
        if os.environ.get(key):
            continue
        try:
            value = secrets.get(key)
        except Exception:
            value = None
        if value not in (None, ""):
            os.environ[key] = str(value)


_apply_streamlit_secrets()

from agents import (  # noqa: E402
    LLM_MODEL,
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    is_api_configured,
)
from learning import build_quiz, random_term as pick_random_term  # noqa: E402
from multi_agent_core import run_pipeline  # noqa: E402
from rag import get_chunk_count, reload_knowledge, search_knowledge  # noqa: E402
from tools import GLOSSARY_PATH, NOTES_DIR  # noqa: E402

TOPIC = "Самокритика и самопринятие"
DISCLAIMER = (
    "⚠️ Ассистент не заменяет консультацию специалиста. "
    "Ответы носят информационный характер."
)
DEFAULT_MODELS = ["qwen2.5:3b", "qwen2.5:7b"]
SYSTEM_MESSAGE = {
    "role": "system",
    "content": (
        "Ты — мультиагентный ассистент по теме «Самокритика и самопринятие». "
        "Отвечай информационно и не заменяй консультацию специалиста."
    ),
}
EXAMPLE_QUESTIONS = [
    "Что такое самокритика и чем она отличается от здоровой ответственности?",
    "Чем самопринятие отличается от самооценки?",
    "Какие когнитивные искажения усиливают самокритику?",
    "Какие практики помогают развивать сострадание к себе?",
]
# --- Загрузка данных и проверка соединения -----------------------------------

@st.cache_data
def load_glossary():
    """Кэширует глоссарий, чтобы не читать файл на каждом перерисовывании."""
    try:
        with GLOSSARY_PATH.open("r", encoding="utf-8") as file:
            return json.load(file)
    except FileNotFoundError:
        return None
    except (json.JSONDecodeError, OSError):
        return {}


def load_test_questions() -> list:
    """Читает test_questions.json из корня проекта."""
    path = Path(__file__).resolve().parent / "test_questions.json"
    try:
        with path.open("r", encoding="utf-8") as file:
            data = json.load(file)
        return data if isinstance(data, list) else []
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return []


@st.cache_data(ttl=10)
def is_ollama_available() -> bool:
    """Проверяет, отвечает ли Ollama по адресу из agents.py."""
    if LLM_PROVIDER != "ollama":
        return False
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        return response.status_code == 200
    except requests.exceptions.RequestException:
        return False


@st.cache_data(ttl=10)
def get_models() -> list:
    """Возвращает модели Ollama или одну модель облачного API."""
    if LLM_PROVIDER != "ollama":
        return [LLM_MODEL]
    try:
        response = requests.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=3)
        response.raise_for_status()
        data = response.json()
        names = [
            str(item.get("name", ""))
            for item in data.get("models", [])
            if item.get("name")
        ]
        names = [name for name in names if "embed" not in name.lower()]
        return names or DEFAULT_MODELS
    except (requests.exceptions.RequestException, ValueError):
        return DEFAULT_MODELS


def is_llm_ready() -> bool:
    """Проверяет, готов ли выбранный провайдер отвечать на вопросы."""
    if LLM_PROVIDER == "openai":
        return is_api_configured()
    return is_ollama_available()


# --- Демо-режим для облака ---------------------------------------------------

def demo_result(question: str) -> dict:
    """Возвращает заглушку для облака, но всё равно показывает RAG-фрагменты."""
    message = (
        "Это демо-версия интерфейса. Полноценный ассистент с работающими "
        "агентами запускается локально с Ollama или с подключённым API — "
        "см. README."
    )
    return {
        "question": question,
        "answer": message,
        "answer_steps": [],
        "sources": [search_knowledge(question)],
        "critique": "В демо-версии Критик не запускается.",
        "final": message,
        "judge": {"score": 0, "reason": "Судья недоступен в демо-версии."},
        "changed": False,
        "demo": True,
    }


# --- Отображение результата --------------------------------------------------

def render_steps(steps: list) -> None:
    """Показывает шаги Ответчика и вызовы инструментов."""
    if not steps:
        st.caption("Инструменты не вызывались.")
        return
    for step in steps:
        st.markdown(f"**Шаг {step.get('step', '?')}**")
        content = step.get("assistant_content") or ""
        if content:
            st.caption(content)
        calls = step.get("tool_calls") or []
        if not calls:
            st.caption("Без вызова инструментов.")
        for call in calls:
            arguments = json.dumps(call.get("args", {}), ensure_ascii=False)
            st.code(f"{call.get('name', 'tool')}({arguments})", language="python")
            st.text(str(call.get("result", "")))


def render_result(result: dict, show_steps: bool, use_judge: bool) -> None:
    """Показывает ответ в трёх колонках: Ответчик, Критик, Корректор."""
    answer = result.get("answer", "")
    critique = result.get("critique", "")
    final = result.get("final", "")

    column_answer, column_critic, column_final = st.columns(3)

    is_demo = bool(result.get("demo"))

    with column_answer:
        st.markdown("#### 1. Ответчик")
        st.markdown(answer or "—")
        sources = result.get("sources") or []
        if sources:
            with st.expander("📚 Источники"):
                for source in sources:
                    st.text(str(source))
        if show_steps and not is_demo:
            with st.expander("🔧 Шаги"):
                render_steps(result.get("answer_steps", []))

    with column_critic:
        st.markdown("#### 2. Критик")
        st.markdown(critique or "—")

    with column_final:
        st.markdown("#### 3. Корректор")
        st.markdown(final or "—")
        if is_demo:
            st.info("Демо-режим: агенты не запускались")
        elif final.strip() != answer.strip():
            st.success("Корректор улучшил ответ")
        else:
            st.info("Критик не нашёл проблем")

    if use_judge and not result.get("demo"):
        judge = result.get("judge") or {}
        score = judge.get("score", 0)
        st.metric("Оценка судьи", f"{score}/10")
        st.caption(judge.get("reason", ""))


def render_history(show_steps: bool, use_judge: bool) -> None:
    """Перерисовывает историю чата из session_state."""
    for entry in st.session_state.messages:
        role = entry.get("role", "assistant")
        if role == "system":
            continue
        with st.chat_message(role):
            if entry.get("kind") == "result":
                render_result(entry.get("result", {}), show_steps, use_judge)
            elif entry.get("kind") == "error":
                st.error(entry.get("content", "Неизвестная ошибка."))
            else:
                st.markdown(entry.get("content", ""))


# --- Обработка вопроса -------------------------------------------------------

def process_question(question: str, model: str, show_steps: bool,
                     use_judge: bool, demo_mode: bool) -> None:
    """Добавляет вопрос в историю и запускает пайплайн."""
    st.session_state.messages.append({
        "role": "user",
        "kind": "text",
        "content": question,
    })

    if demo_mode:
        result = demo_result(question)
    else:
        try:
            with st.spinner("Агенты работают: Ответчик → Критик → Корректор → Судья…"):
                result = run_pipeline(question, model, use_judge=use_judge)
        except ConnectionError as error:
            st.session_state.messages.append({
                "role": "assistant",
                "kind": "error",
                "content": str(error) or "Не удалось подключиться к модели.",
            })
            return
        except requests.exceptions.HTTPError as error:
            status = error.response.status_code if error.response is not None else "?"
            if LLM_PROVIDER == "openai":
                if status == 401:
                    text = "Неверный LLM_API_KEY. Проверьте ключ в секретах приложения."
                elif status == 402:
                    text = "На балансе API недостаточно средств. Пополните счёт."
                elif status == 403:
                    text = "Доступ к модели запрещён. Проверьте тариф и права ключа."
                elif status == 404:
                    text = f"Модель «{model}» не найдена у провайдера API."
                elif status == 429:
                    text = "Превышен лимит запросов к API. Попробуйте позже."
                else:
                    text = f"Ошибка API (HTTP {status}). Попробуйте ещё раз."
            elif status == 404:
                text = (
                    f"Модель «{model}» не найдена. "
                    f"Выполните в терминале: ollama pull {model}"
                )
            else:
                text = f"Ошибка Ollama (HTTP {status}). Попробуйте ещё раз."
            st.session_state.messages.append({
                "role": "assistant",
                "kind": "error",
                "content": text,
            })
            return
        except TimeoutError as error:
            st.session_state.messages.append({
                "role": "assistant",
                "kind": "error",
                "content": str(error) or "Модель не ответила вовремя.",
            })
            return
        except Exception as error:
            st.session_state.messages.append({
                "role": "assistant",
                "kind": "error",
                "content": f"Неожиданная ошибка: {error}",
            })
            return

    st.session_state.messages.append({
        "role": "assistant",
        "kind": "result",
        "result": result,
    })


# --- Вкладка оценки ----------------------------------------------------------

def render_evaluation(model: str, use_judge: bool, demo_mode: bool) -> None:
    """Прогоняет test_questions.json и показывает сводную таблицу."""
    st.subheader("📊 Оценка на тестовых вопросах")
    if demo_mode:
        st.info("Оценка доступна только при локальном запуске. См. README.")
        return

    questions = load_test_questions()
    if not questions:
        st.error("test_questions.json не найден или пуст.")
        return

    st.caption(f"Вопросов в наборе: {len(questions)}")
    if st.button("Прогнать все", type="primary"):
        rows = []
        progress = st.progress(0.0)
        for index, item in enumerate(questions, start=1):
            question = str(item.get("question", ""))
            keywords = item.get("expected_keywords", [])
            try:
                result = run_pipeline(question, model, use_judge=use_judge)
                final = str(result.get("final", ""))
                critique = str(result.get("critique", ""))
                found = any(
                    str(keyword).lower() in final.lower()
                    for keyword in keywords
                )
                critic_found = bool(critique.strip()) and not critique.strip().lower().startswith(
                    "проблем не найдено"
                )
                rows.append({
                    "Вопрос": question,
                    "Найден": "да" if found else "нет",
                    "Критик нашёл": "да" if critic_found else "нет",
                    "Корректор изменил": "да" if result.get("changed") else "нет",
                    "Оценка судьи": int(result.get("judge", {}).get("score", 0)),
                })
            except Exception as error:
                rows.append({
                    "Вопрос": question,
                    "Найден": "ошибка",
                    "Критик нашёл": "—",
                    "Корректор изменил": "—",
                    "Оценка судьи": 0,
                })
                st.warning(f"Вопрос «{question}»: {error}")
            progress.progress(index / len(questions))
        progress.empty()
        st.session_state["evaluation_rows"] = rows

    rows = st.session_state.get("evaluation_rows")
    if not rows:
        st.info("Нажмите «Прогнать все», чтобы получить таблицу.")
        return

    dataframe = pd.DataFrame(rows)
    st.dataframe(dataframe, use_container_width=True)

    scores = [row["Оценка судьи"] for row in rows if row["Оценка судьи"] > 0]
    average = sum(scores) / len(scores) if scores else 0
    critic_cases = sum(1 for row in rows if row["Критик нашёл"] == "да")
    percent = critic_cases / len(rows) * 100 if rows else 0

    metric_average, metric_percent = st.columns(2)
    metric_average.metric("Средняя оценка", f"{average:.1f}/10")
    metric_percent.metric(
        "Доля случаев, где Критик нашёл проблемы",
        f"{percent:.0f}%",
    )


# --- Учебный режим -----------------------------------------------------------

def _next_learning_term(glossary: dict) -> None:
    """Выбирает новый термин для карточки."""
    current = st.session_state.get("learn_term", "")
    term, definition = pick_random_term(glossary, exclude=current)
    st.session_state.learn_term = term
    st.session_state.learn_definition = definition
    st.session_state.learn_revealed = False


def render_learning_mode() -> None:
    """Показывает карточки терминов и мини-тест по глоссарию."""
    glossary = load_glossary() or {}
    st.subheader("🎓 Учебный режим")

    if not glossary:
        st.error("Глоссарий не загружен. Проверьте data/glossary.json.")
        return

    mode = st.radio(
        "Формат",
        ["Карточки", "Тест"],
        horizontal=True,
        key="learning_format",
    )

    if mode == "Карточки":
        if not st.session_state.get("learn_term"):
            _next_learning_term(glossary)

        term = st.session_state.get("learn_term", "")
        definition = st.session_state.get("learn_definition", "")
        st.markdown(f"### {term}")
        st.caption("Вспомните определение, затем проверьте себя.")

        if st.button("Показать определение", key="learn_show"):
            st.session_state.learn_revealed = True

        if st.session_state.get("learn_revealed"):
            st.info(definition)
            left, right = st.columns(2)
            if left.button("Следующий термин", key="learn_next"):
                _next_learning_term(glossary)
                st.rerun()
            if right.button("Я знаю этот термин", key="learn_know"):
                learned = list(st.session_state.get("learned_terms", []))
                if term not in learned:
                    learned.append(term)
                st.session_state.learned_terms = learned
                _next_learning_term(glossary)
                st.rerun()

        learned = set(st.session_state.get("learned_terms", []))
        progress = min(len(learned) / len(glossary), 1.0)
        st.progress(
            progress,
            text=f"Изучено {len(learned)} из {len(glossary)} терминов",
        )
        return

    if "quiz" not in st.session_state:
        st.session_state.quiz = build_quiz(glossary)
        st.session_state.quiz_id = 1
        st.session_state.quiz_checked = False

    quiz = st.session_state.quiz
    if not quiz:
        st.error("Недостаточно терминов для теста.")
        return

    st.caption("Выберите правильное определение для каждого термина.")
    answers = []
    for index, question in enumerate(quiz):
        choice = st.radio(
            f"{index + 1}. Что означает термин «{question['term']}»?",
            question["options"],
            index=None,
            key=f"quiz_{st.session_state.quiz_id}_{index}",
        )
        answers.append(choice)

    if st.button("Проверить", type="primary", key="quiz_check"):
        if any(answer is None for answer in answers):
            st.warning("Ответьте на все вопросы.")
        else:
            score = 0
            for question, answer in zip(quiz, answers):
                if question["options"].index(answer) == question["correct"]:
                    score += 1
            st.session_state.quiz_score = score
            st.session_state.quiz_checked = True

    if st.session_state.get("quiz_checked"):
        score = st.session_state.get("quiz_score", 0)
        st.success(f"Результат: {score} из {len(quiz)}")
        for index, question in enumerate(quiz):
            st.caption(
                f"{index + 1}. {question['term']}: "
                f"{question['options'][question['correct']]}"
            )
        if st.button("Новый тест", key="quiz_new"):
            st.session_state.quiz = build_quiz(glossary)
            st.session_state.quiz_id += 1
            st.session_state.quiz_checked = False
            st.rerun()


# --- Основной интерфейс ------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = [SYSTEM_MESSAGE.copy()]

glossary = load_glossary()
# Если ни Ollama, ни API не готовы, интерфейс остаётся полезным:
# работают RAG и учебный режим, а чат показывает демо-заглушку.
demo_mode = not is_llm_ready() or os.environ.get("DEMO_MODE") == "1"

with st.sidebar:
    st.header("⚙️ Настройки")
    if LLM_PROVIDER == "ollama":
        model = st.selectbox("Модель Ollama", get_models())
    else:
        model = LLM_MODEL
        st.text_input("Модель API", value=LLM_MODEL, disabled=True)

    show_steps = st.checkbox("Показывать шаги Ответчика", value=True)
    use_judge = st.checkbox("Вызывать судью", value=True)
    if st.button("Очистить историю"):
        st.session_state.messages = [SYSTEM_MESSAGE.copy()]
        st.session_state.pop("evaluation_rows", None)
        st.rerun()

    if LLM_PROVIDER == "openai":
        if is_api_configured():
            st.success(f"API готов: {LLM_MODEL}")
        else:
            st.warning("API-ключ не задан")
    elif is_ollama_available():
        st.success("Ollama доступна")
    else:
        st.warning("Ollama недоступна")

    if demo_mode:
        st.caption("Демо-режим: полноценные ответы недоступны.")
    elif LLM_PROVIDER == "openai":
        st.caption("Оценка использует API и расходует лимит запросов.")
    else:
        st.caption("Вкладка «Оценка» работает только при локальном запуске.")

    st.divider()
    st.header("📚 База знаний (RAG)")
    chunk_count = get_chunk_count()
    if st.button("Обновить базу знаний"):
        chunk_count = reload_knowledge()
        st.success(f"База обновлена: {chunk_count} фрагментов.")
    st.caption(f"Фрагментов: {chunk_count}")

    st.divider()
    st.header("🎓 Учебный режим")
    if glossary and st.button("Случайный термин"):
        term, definition = pick_random_term(glossary)
        st.session_state["sidebar_term"] = term
        st.session_state["sidebar_definition"] = definition
    if st.session_state.get("sidebar_term"):
        st.markdown(f"**{st.session_state['sidebar_term']}**")
        st.caption(st.session_state.get("sidebar_definition", ""))

st.title("🧠 Мультиагентный ассистент психолога")
st.subheader(TOPIC)
st.caption(DISCLAIMER)

if glossary is None:
    st.warning("glossary.json не найден в data/")
elif not glossary:
    st.warning("glossary.json повреждён или пуст.")
if not NOTES_DIR.exists():
    st.warning("Папка data/notes/ не найдена")

if demo_mode:
    st.info(
        "Это демо-версия интерфейса. Для полноценных ответов нужны "
        "локальная Ollama или API-ключ. RAG и учебный режим работают и здесь."
    )

tab_names = ["💬 Чат", "🎓 Учебный режим"]
if not demo_mode:
    tab_names.append("📊 Оценка")
tabs = st.tabs(tab_names)

with tabs[0]:
    if len(st.session_state.messages) == 1:
        st.markdown(
            "Здравствуйте! Я помогу разобраться в теме самокритики и "
            "самопринятия. Выберите пример вопроса или напишите свой."
        )
        example_columns = st.columns(2)
        for index, example in enumerate(EXAMPLE_QUESTIONS):
            with example_columns[index % 2]:
                if st.button(example, key=f"example_{index}"):
                    process_question(example, model, show_steps, use_judge, demo_mode)
                    st.rerun()

    render_history(show_steps, use_judge)

    prompt = st.chat_input("Ваш вопрос:")
    if prompt and prompt.strip():
        process_question(prompt.strip(), model, show_steps, use_judge, demo_mode)
        st.rerun()

with tabs[1]:
    render_learning_mode()

if not demo_mode:
    with tabs[2]:
        render_evaluation(model, use_judge, demo_mode)
