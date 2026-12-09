# Как выложить проект самому

Инструкция для сдачи работы: GitHub + Streamlit Community Cloud + ключ Groq.
Ключ API нигде не коммитится — он хранится только в Streamlit Secrets.

## Что понадобится

- аккаунт GitHub;
- аккаунт Streamlit Community Cloud (вход через GitHub);
- ключ Groq: <https://console.groq.com/keys> (начинается с `gsk_`);
- архив проекта или папка `psych-assistant-self-criticism`.

## Вариант 1. Через сайт GitHub, без терминала

1. Распакуйте архив в папку `psych-assistant-self-criticism`.
2. Войдите на <https://github.com> в **обычном браузере**
   (не во встроенном: Google блокирует вход из встроенных браузеров).
3. Нажмите **New repository**.
4. Заполните:
   - Repository name: `psych-assistant-self-criticism`;
   - Public;
   - не ставьте галочки README, .gitignore и license.
5. Нажмите **Create repository**.
6. На странице пустого репозитория выберите
   **uploading an existing file**.
7. Перетащите **содержимое** папки проекта так, чтобы `app.py`, `agents.py`,
   `requirements.txt` и папка `data/` лежали в корне репозитория.
   Не загружайте саму папку `psych-assistant-self-criticism` как вложенную.
8. Нажмите **Commit changes**.
9. Проверьте, что в репозитории есть `app.py`, `data/source.txt`,
   `rag.py`, `learning.py`, `requirements.txt`, `runtime.txt`.

## Вариант 2. Через git

```bash
cd psych-assistant-self-criticism
git init
git add .
git commit -m "Мультиагентный ассистент: самокритика и самопринятие"
git branch -M main
git remote add origin https://github.com/<username>/psych-assistant-self-criticism.git
git push -u origin main
```

Если Git попросит пароль, используйте не пароль от GitHub, а вход через
браузер или Personal Access Token с правом `repo`. В обычном браузере
вход через Google работает.

## Streamlit Community Cloud

1. Откройте <https://share.streamlit.io>.
2. Войдите через GitHub (в обычном браузере).
3. Нажмите **New app**.
4. Выберите репозиторий `psych-assistant-self-criticism`, ветку `main`,
   файл `app.py`.
5. В **Advanced settings** выберите Python **3.11**
   (в проекте есть `runtime.txt`).
6. Нажмите **Deploy** и дождитесь сборки.

## Секреты Groq

1. Откройте <https://console.groq.com/keys>.
2. Создайте ключ и скопируйте его (он показывается один раз).
3. В Streamlit Cloud откройте приложение → **Settings → Secrets**.
4. Вставьте:

```toml
LLM_PROVIDER = "groq"
LLM_API_KEY = "gsk_..."
LLM_BASE_URL = "https://api.groq.com/openai/v1"
LLM_MODEL = "llama-3.3-70b-versatile"
```

5. Нажмите **Save**. Приложение перезапустится.
6. В сайдбаре должно появиться **«API готов: llama-3.3-70b-versatile»**.

Ключ нельзя вставлять в `app.py`, `README.md`, `secrets.example.toml` или
коммитить в Git. Настоящий файл `secrets.toml` уже в `.gitignore`.

## Проверка перед сдачей

1. Откройте публичный адрес `https://<имя>.streamlit.app`.
2. Задайте вопрос «Что такое токсический стыд?».
3. Проверьте:
   - в блоке «📚 Источники» есть `chunk-007`;
   - Критик сверился с глоссарием;
   - Корректор переписал ответ;
   - Судья выставил оценку;
   - вкладка «🎓 Учебный режим» открывает карточки и тест.
4. Проверьте вкладку «📊 Оценка» на 2–3 вопросах, не на всех 9 сразу:
   каждый прогон расходует лимит Groq.
5. Скопируйте публичную ссылку и добавьте её в README вместо строки
   «будет добавлена после деплоя».

## Что сдавать

- ссылку на публичный сайт Streamlit;
- ссылку на GitHub-репозиторий (там видны 10 коммитов);
- при необходимости — архив проекта.

## Если что-то не работает

| Симптом | Решение |
| --- | --- |
| «This account does not support password sign-in» | Войдите через Google в обычном браузере |
| Google пишет «браузер небезопасен» | Не используйте встроенный браузер, откройте Chrome/Edge |
| В сайдбаре «API-ключ не задан» | Секреты добавлены не в то приложение или не нажато Save |
| HTTP 401 | Ключ Groq неверный или отозван |
| HTTP 404 | Проверьте `LLM_MODEL` и `LLM_BASE_URL` |
| HTTP 429 | Исчерпан лимит Groq, подождите |
| Приложение в демо-режиме | Не загрузились секреты или не выбран провайдер Groq |
| Долгий ответ | Четыре агента делают несколько последовательных запросов |

## Быстрая проверка локально

```bash
pip install -r requirements.txt
ollama pull qwen2.5:3b
streamlit run app.py
python test_tools.py
```

Ожидаемо: `Пройдено 12 из 12 тестов.`
