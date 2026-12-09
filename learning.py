"""Учебный режим: карточки терминов и мини-тест по глоссарию."""

import random


def get_terms(glossary) -> list:
    """Возвращает список пар «термин — определение»."""
    if not isinstance(glossary, dict):
        return []
    terms = []
    for term, definition in glossary.items():
        term_text = str(term).strip()
        definition_text = str(definition).strip()
        if term_text and definition_text:
            terms.append((term_text, definition_text))
    return terms


def random_term(glossary, exclude: str | None = None) -> tuple:
    """Выбирает случайный термин, по возможности не повторяя предыдущий."""
    terms = get_terms(glossary)
    if not terms:
        return ("", "")
    if exclude and len(terms) > 1:
        filtered = [item for item in terms if item[0] != exclude]
        if filtered:
            terms = filtered
    return random.choice(terms)


def build_quiz(glossary, count: int = 5) -> list:
    """Собирает тест: термин и четыре варианта определения."""
    terms = get_terms(glossary)
    if len(terms) < 4:
        return []

    count = max(1, min(int(count), len(terms)))
    selected = random.sample(terms, count)
    definitions = [definition for _, definition in terms]

    questions = []
    for term, correct_definition in selected:
        distractors = random.sample(
            [item for item in definitions if item != correct_definition],
            3,
        )
        options = distractors + [correct_definition]
        random.shuffle(options)
        questions.append({
            "term": term,
            "options": options,
            "correct": options.index(correct_definition),
        })
    return questions
