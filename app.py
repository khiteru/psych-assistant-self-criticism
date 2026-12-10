"""Streamlit-интерфейс мультиагентного ассистента.
Здесь только UI. Логика вынесена в отдельные модули.
"""
import json
import os
import re
from io import BytesIO
from pathlib import Path
from pypdf import PdfReader

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Ассистент психолога", page_icon="🧠", layout="wide")

# --- Секреты и импорты (без изменений) ---
from app_utils import (
    _apply_streamlit_secrets, load_glossary, load_test_questions,
    is_ollama_available, get_models, is_llm_ready
)
_apply_streamlit_secrets()

from agents import LLM_MODEL, LLM_PROVIDER, is_api_configured
from multi_agent_core import run_pipeline
from rag import get_chunk_count, reload_knowledge, search_knowledge
from tools import GLOSSARY_PATH, NOTES_DIR
from learning_ui import render_learning_mode

# --- Константы ---
TOPIC = "Самокритика и самопринятие"
DISCLAIMER = "⚠️ Ассистент не заменяет консультацию специалиста. Ответы носят информационный характер."
DEFAULT_MODELS = ["qwen2.5:3b", "qwen2.5:7b"]
SYSTEM_MESSAGE = {"role": "system", "content": f"Ты — мультиагентный ассистент по теме «{TOPIC}». Отвечай информационно и не заменяй консультацию специалиста."}
EXAMPLE_QUESTIONS = [
    "Что такое самокритика и чем она отличается от здоровой ответственности?",
    "Чем самопринятие отличается от самооценки?",
    "Какие когнитивные искажения усиливают самокритику?",
    "Какие практики помогают развивать сострадание к себе?",
]

def add_pdf_files(uploaded_files):
    """Добавляет несколько PDF в общую базу знаний RAG."""
    data_dir = Path(__file__).resolve().parent / "data"
    data_dir.mkdir(exist_ok=True)

    chunks_path = data_dir / "chunks.jsonl"

    existing = []
    if chunks_path.exists():
        with chunks_path.open("r", encoding="utf-8") as f:
            for line in f:
                try:
                    existing.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

    known_sources = {item.get("source") for item in existing}
    added = 0
    processed = []
    errors = []

    for pdf in uploaded_files:
        source_name = pdf.name

        if source_name in known_sources:
            continue

        try:
            reader = PdfReader(BytesIO(pdf.getvalue()))
            text = "\n\n".join(
                page.extract_text() or ""
                for page in reader.pages
            ).strip()

            if len(text) < 100:
                errors.append(f"{source_name}: мало извлечённого текста")
                continue

            paragraphs = [
                p.strip() for p in re.split(r"\n\s*\n", text)
                if p.strip()
            ]

            buffer = ""
            for paragraph in paragraphs:
                while len(paragraph) > 1200:
                    part, paragraph = paragraph[:1200], paragraph[1200:]
                    if buffer:
                        existing.append({
                            "id": f"pdf-{len(existing)+1}",
                            "text": buffer,
                            "source": source_name
                        })
                        added += 1
                        buffer = ""

                    existing.append({
                        "id": f"pdf-{len(existing)+1}",
                        "text": part,
                        "source": source_name
                    })
                    added += 1

                candidate = (buffer + "\n\n" + paragraph).strip()
                if len(candidate) <= 1200:
                    buffer = candidate
                else:
                    if buffer:
                        existing.append({
                            "id": f"pdf-{len(existing)+1}",
                            "text": buffer,
                            "source": source_name
                        })
                        added += 1
                    buffer = paragraph

            if buffer:
                existing.append({
                    "id": f"pdf-{len(existing)+1}",
                    "text": buffer,
                    "source": source_name
                })
                added += 1

            processed.append(source_name)
            known_sources.add(source_name)

        except Exception as error:
            errors.append(f"{source_name}: {error}")

    if added:
        with chunks_path.open("w", encoding="utf-8") as f:
            for item in existing:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

        reload_knowledge()

    return added, processed, errors
    
# --- Демо-режим и отображение результата (как было) ---
def demo_result(question: str) -> dict:
    message = "Это демо-версия. Полноценный ассистент работает локально или с API. См. README."
    return {
        "question": question, "answer": message, "answer_steps": [],
        "sources": [search_knowledge(question)], "critique": "В демо-версии Критик не запускается.",
        "final": message, "judge": {"score": 0, "reason": "Судья недоступен."}, "changed": False, "demo": True,
    }

def render_steps(steps: list) -> None:
    if not steps:
        st.caption("Инструменты не вызывались.")
        return
    for step in steps:
        st.markdown(f"**Шаг {step.get('step', '?')}**")
        if step.get("assistant_content"):
            st.caption(step["assistant_content"])
        for call in step.get("tool_calls") or []:
            st.code(f"{call.get('name')}({json.dumps(call.get('args', {}), ensure_ascii=False)})", language="python")
            st.text(str(call.get("result", "")))

def render_result(result: dict, show_steps: bool, use_judge: bool) -> None:
    answer, critique, final = result.get("answer", ""), result.get("critique", ""), result.get("final", "")
    col1, col2, col3 = st.columns(3)
    is_demo = bool(result.get("demo"))

    with col1:
        st.markdown("#### 1. Ответчик")
        st.markdown(answer or "—")
        if result.get("sources"):
            with st.expander("📚 Источники"):
                for s in result["sources"]: st.text(str(s))
        if show_steps and not is_demo:
            with st.expander("🔧 Шаги"): render_steps(result.get("answer_steps", []))
    with col2:
        st.markdown("#### 2. Критик")
        st.markdown(critique or "—")
    with col3:
        st.markdown("#### 3. Корректор")
        st.markdown(final or "—")
        if is_demo: st.info("Демо-режим")
        elif final.strip() != answer.strip(): st.success("Корректор улучшил ответ")
        else: st.info("Критик не нашёл проблем")

    # Оценка судьи (исправлено на st.metric)
    if use_judge and not is_demo:
        judge = result.get("judge") or {}
        st.metric("Оценка судьи", f"{judge.get('score', 0)}/10")
        st.caption(judge.get("reason", ""))

def render_history(show_steps: bool, use_judge: bool) -> None:
    for entry in st.session_state.messages:
        if entry.get("role") == "system": continue
        with st.chat_message(entry.get("role", "assistant")):
            if entry.get("kind") == "result": render_result(entry["result"], show_steps, use_judge)
            elif entry.get("kind") == "error": st.error(entry.get("content", ""))
            else: st.markdown(entry.get("content", ""))

def process_question(question: str, model: str, show_steps: bool, use_judge: bool, demo_mode: bool) -> None:
    st.session_state.messages.append({"role": "user", "kind": "text", "content": question})
    if demo_mode:
        result = demo_result(question)
    else:
        try:
            with st.spinner("Агенты работают..."):
                result = run_pipeline(question, model, use_judge=use_judge)
        except Exception as e:
            st.session_state.messages.append({"role": "assistant", "kind": "error", "content": f"Ошибка: {e}"})
            return
    st.session_state.messages.append({"role": "assistant", "kind": "result", "result": result})

def render_evaluation(model: str, use_judge: bool, demo_mode: bool) -> None:
    st.subheader("📊 Оценка на тестовых вопросах")
    if demo_mode: return st.info("Оценка доступна только локально.")
    questions = load_test_questions()
    if not questions: return st.error("test_questions.json не найден.")
    if st.button("Прогнать все"):
        rows = []
        progress = st.progress(0.0)
        for i, item in enumerate(questions, 1):
            q = str(item.get("question", ""))
            try:
                res = run_pipeline(q, model, use_judge=use_judge)
                final, critique = str(res.get("final", "")), str(res.get("critique", ""))
                found = any(str(k).lower() in final.lower() for k in item.get("expected_keywords", []))
                critic_found = bool(critique.strip()) and not critique.strip().lower().startswith("проблем не найдено")
                rows.append({"Вопрос": q, "Найден": "да" if found else "нет", "Критик нашёл": "да" if critic_found else "нет", "Корректор изменил": "да" if res.get("changed") else "нет", "Оценка судьи": int(res.get("judge", {}).get("score", 0))})
            except Exception as e:
                rows.append({"Вопрос": q, "Найден": "ошибка", "Критик нашёл": "—", "Корректор изменил": "—", "Оценка судьи": 0})
            progress.progress(i / len(questions))
        progress.empty()
        st.session_state["eval_rows"] = rows
    rows = st.session_state.get("eval_rows")
    if not rows: return st.info("Нажмите «Прогнать все».")
    df = pd.DataFrame(rows)
    st.dataframe(df, use_container_width=True)
    scores = [r["Оценка судьи"] for r in rows if r["Оценка судьи"] > 0]
    avg = sum(scores) / len(scores) if scores else 0
    critic_pct = sum(1 for r in rows if r["Критик нашёл"] == "да") / len(rows) * 100
    c1, c2 = st.columns(2)
    c1.metric("Средняя оценка", f"{avg:.1f}/10")
    c2.metric("Доля случаев с проблемами у Критика", f"{critic_pct:.0f}%")

# --- Основной интерфейс ---
if "messages" not in st.session_state:
    st.session_state.messages = [SYSTEM_MESSAGE.copy()]
glossary = load_glossary()
demo_mode = not is_llm_ready() or os.environ.get("DEMO_MODE") == "1"

with st.sidebar:
    st.header("⚙️ Настройки")
    model = st.selectbox("Модель", get_models()) if LLM_PROVIDER == "ollama" else LLM_MODEL
    show_steps = st.checkbox("Показывать шаги Ответчика", value=True)
    use_judge = st.checkbox("Вызывать судью", value=False)
    if st.button("Очистить историю"):
        st.session_state.messages = [SYSTEM_MESSAGE.copy()]
        st.session_state.pop("eval_rows", None)
        st.rerun()
    if is_llm_ready(): st.success(f"API готов: {LLM_MODEL}")
    else: st.warning("API/Ollama недоступна")
    st.divider()
    st.header("📚 Библиотека знаний")

uploaded_pdfs = st.file_uploader(
    "Загрузите книги и статьи (PDF)",
    type=["pdf"],
    accept_multiple_files=True
)

if st.button("Добавить документы", disabled=not uploaded_pdfs):
    with st.spinner("Обрабатываю документы..."):
        added, processed, errors = add_pdf_files(uploaded_pdfs)

    if added:
        st.success(f"Добавлено фрагментов: {added}")

    if processed:
        st.write("Обработанные документы:")
        for name in processed:
            st.caption("✓ " + name)

    for error in errors:
        st.warning(error)

if st.button("🔄 Обновить базу"):
    reload_knowledge()

st.metric("Фрагментов в базе", get_chunk_count())
    if st.button("Обновить"): reload_knowledge()
    st.caption(f"Фрагментов: {get_chunk_count()}")

st.title("🧠 Мультиагентный ассистент психолога")
st.subheader(TOPIC)
st.caption(DISCLAIMER)
if not glossary: st.warning("glossary.json не найден.")
if not NOTES_DIR.exists(): st.warning("Папка data/notes/ не найдена")
if demo_mode: st.info("Демо-версия. Полноценные ответы требуют Ollama или API.")

tabs = st.tabs(["💬 Чат", "🎓 Учебный режим", "📊 Оценка"])
with tabs[0]:
    if len(st.session_state.messages) == 1:
        st.markdown("Здравствуйте! Выберите пример или напишите свой вопрос.")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLE_QUESTIONS):
            if cols[i % 2].button(q): process_question(q, model, show_steps, use_judge, demo_mode); st.rerun()
    render_history(show_steps, use_judge)
    if prompt := st.chat_input("Ваш вопрос:"):
        process_question(prompt, model, show_steps, use_judge, demo_mode); st.rerun()
with tabs[1]: render_learning_mode()
with tabs[2]: render_evaluation(model, use_judge, demo_mode)
