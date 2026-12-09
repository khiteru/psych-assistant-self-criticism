"""Учебный режим: карточки терминов и мини-тест."""
import streamlit as st
from learning import build_quiz, random_term as pick_random_term
from app_utils import load_glossary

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

    mode = st.radio("Формат", ["Карточки", "Тест"], horizontal=True, key="learning_format")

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
                _next_learning_term(glossary); st.rerun()
            if right.button("Я знаю этот термин", key="learn_know"):
                learned = list(st.session_state.get("learned_terms", []))
                if term not in learned: learned.append(term)
                st.session_state.learned_terms = learned
                _next_learning_term(glossary); st.rerun()

        learned = set(st.session_state.get("learned_terms", []))
        progress = min(len(learned) / len(glossary), 1.0)
        st.progress(progress, text=f"Изучено {len(learned)} из {len(glossary)} терминов")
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
        choice = st.radio(f"{index + 1}. Что означает термин «{question['term']}»?", question["options"], index=None, key=f"quiz_{st.session_state.quiz_id}_{index}")
        answers.append(choice)

    if st.button("Проверить", type="primary", key="quiz_check"):
        if any(answer is None for answer in answers):
            st.warning("Ответьте на все вопросы.")
        else:
            score = 0
            for question, answer in zip(quiz, answers):
                if question["options"].index(answer) == question["correct"]: score += 1
            st.session_state.quiz_score = score
            st.session_state.quiz_checked = True

    if st.session_state.get("quiz_checked"):
        score = st.session_state.get("quiz_score", 0)
        st.success(f"Результат: {score} из {len(quiz)}")
        for index, question in enumerate(quiz):
            st.caption(f"{index + 1}. {question['term']}: {question['options'][question['correct']]}")
        if st.button("Новый тест", key="quiz_new"):
            st.session_state.quiz = build_quiz(glossary)
            st.session_state.quiz_id += 1
            st.session_state.quiz_checked = False
            st.rerun()
