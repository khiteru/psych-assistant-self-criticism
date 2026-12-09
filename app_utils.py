"""Вспомогательные функции для Streamlit-интерфейса."""
import json
import os
from pathlib import Path

import requests
import streamlit as st

# --- Секреты и проверка окружения ---

def _streamlit_secrets_available() -> bool:
    """Проверяет, есть ли локальный файл секретов или облачный запуск."""
    paths = (
        Path.home() / ".streamlit" / "secrets.toml",
        Path(__file__).resolve().parent / ".streamlit" / "secrets.toml",
        Path("/app/.streamlit/secrets.toml"),
    )
    if any(path.exists() for path in paths):
        return True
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
        "LLM_PROVIDER", "LLM_API_KEY", "OPENAI_API_KEY", "OPENROUTER_API_KEY",
        "GROQ_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "OLLAMA_BASE_URL", "DEMO_MODE",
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


# --- Загрузка данных ---

@st.cache_data
def load_glossary():
    """Кэширует глоссарий, чтобы не читать файл на каждом перерисовывании."""
    from tools import GLOSSARY_PATH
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


# --- Проверка доступности моделей ---

@st.cache_data(ttl=10)
def is_ollama_available() -> bool:
    """Проверяет, отвечает ли Ollama по адресу из agents.py."""
    from agents import LLM_PROVIDER, OLLAMA_BASE_URL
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
    from agents import LLM_PROVIDER, LLM_MODEL, OLLAMA_BASE_URL, DEFAULT_MODELS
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
    from agents import LLM_PROVIDER, is_api_configured
    if LLM_PROVIDER == "openai":
        return is_api_configured()
    return is_ollama_available()
