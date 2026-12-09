"""Пайплайн мультиагентной системы.

Модуль импортируется интерфейсом, поэтому здесь нет print() и input().
Все сетевые ошибки пробрасываются наверх и обрабатываются в app.py.
"""

from agents import (
    answer_agent,
    corrector_agent,
    critic_agent,
    judge_agent,
)


def run_pipeline(question: str, model: str, use_judge: bool = True) -> dict:
    """Прогоняет вопрос через цепочку Ответчик -> Критик -> Корректор -> Судья.

    Возвращает словарь с исходным ответом, замечаниями, итоговым ответом,
    шагами Ответчика и оценкой Судьи.
    """
    answer_result = answer_agent(question, model)
    answer = answer_result.get("answer", "")
    steps = answer_result.get("steps", [])

    # Собираем найденные RAG-фрагменты, чтобы показать источники в интерфейсе.
    sources = list(answer_result.get("sources", []))
    for step in steps:
        for call in step.get("tool_calls", []):
            if call.get("name") == "search_knowledge":
                result = str(call.get("result", "")).strip()
                if result and result not in sources:
                    sources.append(result)

    # Если Ответчик не справился, остальных агентов вызывать бессмысленно.
    if isinstance(answer, str) and answer.startswith("Ответчик не смог"):
        return {
            "question": question,
            "answer": answer,
            "answer_steps": steps,
            "sources": sources,
            "critique": "",
            "final": answer,
            "judge": {
                "score": 0,
                "reason": "Агенты не вызывались: Ответчик не справился.",
            },
            "changed": False,
        }

    critique = critic_agent(question, answer, model)
    final = corrector_agent(question, answer, critique, model)

    if use_judge:
        judge = judge_agent(question, answer, final, model)
    else:
        judge = {"score": 0, "reason": "Судья отключён в настройках."}

    return {
        "question": question,
        "answer": answer,
        "answer_steps": steps,
        "sources": sources,
        "critique": critique,
        "final": final,
        "judge": judge,
        "changed": final.strip() != answer.strip(),
    }
