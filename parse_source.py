"""Вспомогательный парсер PDF -> текст и chunks.jsonl.

Запуск:
    python parse_source.py
    python parse_source.py --input data/source.pdf
    python parse_source.py --input data/raw

Скрипт извлекает текст через pypdf. Если текста меньше 5000 символов,
source.txt не перезаписывается: лучше остановиться, чем индексировать пустоту.
"""

import argparse
import json
import re
from pathlib import Path

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
DEFAULT_OUTPUT = DATA_DIR / "source.txt"
DEFAULT_CHUNKS = DATA_DIR / "chunks.jsonl"
MIN_CHARACTERS = 5000


def find_pdf_files(input_path: Path) -> list:
    """Возвращает список PDF-файлов для обработки."""
    if input_path.is_dir():
        return sorted(input_path.glob("*.pdf"))
    if input_path.is_file() and input_path.suffix.lower() == ".pdf":
        return [input_path]
    return []


def extract_text(pdf_files: list) -> str:
    """Извлекает и слегка очищает текст из всех PDF."""
    pages = []
    for pdf_file in pdf_files:
        reader = PdfReader(str(pdf_file))
        for page in reader.pages:
            page_text = page.extract_text() or ""
            if page_text.strip():
                pages.append(page_text.strip())

    text = "\n\n".join(pages)
    # Убираем лишние пробелы в конце строк и слишком большие пустые блоки.
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_into_chunks(text: str, source_name: str, max_chars: int = 1200) -> list:
    """Делит текст на абзацы-чанки примерно по max_chars символов."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", text) if part.strip()]
    chunks = []
    buffer = ""

    for paragraph in paragraphs:
        candidate = f"{buffer}\n\n{paragraph}".strip() if buffer else paragraph
        if len(candidate) <= max_chars:
            buffer = candidate
            continue
        if buffer:
            chunks.append(buffer)
        # Если один абзац длиннее лимита, режем его по предложениям.
        if len(paragraph) > max_chars:
            sentences = re.split(r"(?<=[.!?])\s+", paragraph)
            buffer = ""
            for sentence in sentences:
                candidate = f"{buffer} {sentence}".strip() if buffer else sentence
                if len(candidate) <= max_chars:
                    buffer = candidate
                else:
                    if buffer:
                        chunks.append(buffer)
                    buffer = sentence
        else:
            buffer = paragraph

    if buffer:
        chunks.append(buffer)

    return [
        {"id": f"chunk-{index:03d}", "text": chunk, "source": source_name}
        for index, chunk in enumerate(chunks, start=1)
    ]


def main() -> int:
    """Точка входа: читает PDF, проверяет объём, сохраняет результаты."""
    parser = argparse.ArgumentParser(description="PDF -> source.txt и chunks.jsonl")
    parser.add_argument(
        "--input",
        default=str(DEFAULT_OUTPUT.with_suffix(".pdf")),
        help="PDF-файл или папка с PDF (по умолчанию data/source.pdf)",
    )
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--chunks", default=str(DEFAULT_CHUNKS))
    args = parser.parse_args()

    if PdfReader is None:
        print("pypdf не установлен. Выполните: pip install pypdf==5.1.0")
        return 1

    input_path = Path(args.input)
    if not input_path.is_absolute():
        input_path = BASE_DIR / input_path

    pdf_files = find_pdf_files(input_path)
    if not pdf_files:
        print(f"PDF не найдены: {input_path}")
        return 1

    try:
        text = extract_text(pdf_files)
    except Exception as error:
        print(f"Не удалось извлечь текст: {error}")
        return 1

    characters = len(text)
    print(f"Извлечено {characters} символов из {len(pdf_files)} PDF.")
    if characters < MIN_CHARACTERS:
        print(
            f"Слишком мало текста (< {MIN_CHARACTERS}). "
            "source.txt не сохранён, чтобы не индексировать пустоту."
        )
        return 1

    output_path = Path(args.output)
    if not output_path.is_absolute():
        output_path = BASE_DIR / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text + "\n", encoding="utf-8")
    print(f"Сохранено: {output_path}")

    chunks_path = Path(args.chunks)
    if not chunks_path.is_absolute():
        chunks_path = BASE_DIR / chunks_path
    source_name = ", ".join(pdf.name for pdf in pdf_files)
    chunks = split_into_chunks(text, source_name)
    chunks_path.parent.mkdir(parents=True, exist_ok=True)
    with chunks_path.open("w", encoding="utf-8") as file:
        for chunk in chunks:
            file.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"Сохранено: {chunks_path} ({len(chunks)} чанков)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
