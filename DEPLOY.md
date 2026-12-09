# Публикация на Streamlit Community Cloud

Инструкция для варианта C2: сайт работает не как заглушка, а отвечает через
внешний OpenAI-совместимый API. Локальная Ollama в облаке недоступна, поэтому
для публичной версии нужен ключ провайдера.

## 1. Что понадобится

- аккаунт GitHub;
- аккаунт Streamlit Community Cloud (вход через GitHub);
- API-ключ одного из провайдеров:
  - Groq — `https://api.groq.com/openai/v1` (выбран для публичной версии);
  - OpenRouter — `https://openrouter.ai/api/v1`;
  - OpenAI — `https://api.openai.com/v1`.

Модель должна поддерживать **tool calling** (function calls): без этого
Критик не сможет вызвать `lookup_glossary`, а Ответчик — `search_knowledge`.
Проверенные варианты: `openai/gpt-4o-mini` (OpenRouter), `gpt-4o-mini`
(OpenAI), `llama-3.3-70b-versatile` (Groq).

## 2. Репозиторий на GitHub

```bash
git init
git add .
git commit -m "Публикация мультиагентного ассистента"
git branch -M main
git remote add origin https://github.com/<username>/psych-assistant-self-criticism.git
git push -u origin main
```

Проверьте, что в репозиторий не попали секреты:

```bash
git ls-files | findstr /i "secret .env"
```

Команда не должна находить настоящий `secrets.toml` или `.env`.
В проекте есть только безопасный пример `secrets.example.toml`.

## 3. Приложение в Streamlit Cloud

1. Откройте <https://share.streamlit.io> и войдите через GitHub.
2. Нажмите **New app**.
3. Выберите репозиторий, ветку `main` и файл `app.py`.
4. В **Advanced settings → Python version** выберите **3.11**
   (в проекте также лежит `runtime.txt`).
5. Нажмите **Deploy**.

## 4. Секреты

В приложении откройте **Settings → Secrets** и вставьте один из блоков.

Groq (выбран для публичной версии):

```toml
LLM_PROVIDER = "groq"
LLM_API_KEY = "gsk_..."
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "llama-3.3-70b-versatile"
```

OpenRouter:

```toml
LLM_PROVIDER = "openrouter"
LLM_API_KEY = "sk-or-v1-..."
LLM_BASE_URL = "https://openrouter.ai/api/v1"
LLM_MODEL = "openai/gpt-4o-mini"
```

OpenAI:

```toml
LLM_PROVIDER = "openai"
LLM_API_KEY = "sk-..."
LLM_BASE_URL = "https://api.openai.com/v1"
LLM_MODEL = "gpt-4o-mini"
```

После сохранения приложение перезапустится. В сайдбаре должно появиться
«API готов: <модель>», а вкладка «📊 Оценка» — стать доступной.

`app.py` переносит значения из Streamlit Secrets в переменные окружения до
импорта агентов. Настоящий `secrets.toml` в Git не коммитится.

## 5. Проверка публичной версии

1. Откройте публичный адрес вида `https://<app-name>.streamlit.app`.
2. Задайте вопрос «Что такое токсический стыд?».
3. Убедитесь, что:
   - Ответчик вызвал `search_knowledge` или `lookup_glossary`;
   - в блоке «📚 Источники» видны фрагменты `chunk-...`;
   - Критик сверился с глоссарием;
   - Судья выставил оценку;
   - вкладка «🎓 Учебный режим» показывает карточки и тест.
4. Проверьте вкладку «📊 Оценка» на 2–3 вопросах, чтобы не тратить лимит
   запросов на полный прогон.

## 6. Если что-то не работает

| Симптом | Что проверить |
| --- | --- |
| «API-ключ не задан» | Секреты сохранены не в том приложении или не перезапущены |
| HTTP 401 | Ключ неверный или отозван |
| HTTP 402 | Закончились средства у провайдера |
| HTTP 404 | Неверное имя модели для этого провайдера |
| HTTP 429 | Исчерпан лимит запросов, подождите или смените модель |
| Модель не вызывает инструменты | Выберите модель с поддержкой tool calling |
| Долгий ответ | Четыре агента делают несколько последовательных запросов |

## 7. Обновление сайта

Streamlit Cloud пересобирает приложение после каждого `git push` в ветку,
указанную при создании. Секреты при обновлении кода сохраняются.
