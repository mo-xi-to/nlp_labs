from __future__ import annotations

import os
from pathlib import Path

os.environ["HF_HOME"] = str(Path(__file__).resolve().parent / ".cache")

import argparse
import re
from dataclasses import dataclass
from typing import Final

import numpy as np
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

SEED: Final[int] = 42
np.random.seed(SEED)
torch.manual_seed(SEED)

DEFAULT_MODEL_NAME: Final[str] = "ai-forever/rugpt3large_based_on_gpt2"
DEFAULT_PROMPT: Final[str] = "Сравнительная характеристика двух процессов. Первый из них — это то, что"
TARGET_FIRST_WORD: Final[str] = "происходит"
TARGET_SECOND_WORD: Final[str] = "отличается"


@dataclass(frozen=True, slots=True)
class ValidationResult:
    """Результат проверки наличия и порядка целевых слов в тексте"""

    has_first: bool
    has_second: bool
    is_ordered: bool
    first_index: int
    second_index: int

    @property
    def is_success(self) -> bool:
        """Флаг успешного выполнения условий лабораторной работы"""
        return self.has_first and self.has_second and self.is_ordered


class RuGPTTextGenerator:
    """Генератор текста на основе foundation-модели RuGPT от Sber AI"""

    def __init__(self, model_name_or_path: str = DEFAULT_MODEL_NAME) -> None:
        print(f"Загрузка модели '{model_name_or_path}'...", flush=True)
        self.tokenizer = GPT2Tokenizer.from_pretrained(model_name_or_path)
        self.model = GPT2LMHeadModel.from_pretrained(model_name_or_path)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Модель успешно загружена.\n")

    def generate(
        self,
        text: str,
        max_length: int = 150,
        repetition_penalty: float = 2.2,
        top_k: int = 8,
        top_p: float = 0.90,
        temperature: float = 1.0,
        do_sample: bool = True,
        num_beams: int = 1,
        no_repeat_ngram_size: int = 3,
    ) -> str:
        """Генерация текстовой последовательности по заданному префиксу"""
        input_ids = self.tokenizer.encode(text, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                input_ids,
                max_length=max_length,
                repetition_penalty=repetition_penalty,
                do_sample=do_sample,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                num_beams=num_beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(outputs[0], clean_up_tokenization_spaces=False)


def validate_target_words(
    text: str,
    first_word: str = TARGET_FIRST_WORD,
    second_word: str = TARGET_SECOND_WORD,
) -> ValidationResult:
    """Проверяет вхождение целевых слов с учетом регистра, словоформ и порядка"""
    first_pattern = re.compile(rf"\b{re.escape(first_word)}\b", re.IGNORECASE)
    second_pattern = re.compile(rf"\b{re.escape(second_word)}\b", re.IGNORECASE)

    first_match = first_pattern.search(text)
    second_match = second_pattern.search(text)

    has_first = first_match is not None
    has_second = second_match is not None

    first_idx = first_match.start() if first_match else -1
    second_idx = second_match.start() if second_match else -1

    is_ordered = has_first and has_second and (first_idx < second_idx)

    return ValidationResult(
        has_first=has_first,
        has_second=has_second,
        is_ordered=is_ordered,
        first_index=first_idx,
        second_index=second_idx,
    )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Генерация текста с использованием языковой модели RuGPT от Sber AI"
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL_NAME,
        type=str,
        help="Идентификатор модели RuGPT на Hugging Face (по умолчанию: rugpt3large)",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        type=str,
        help="Входной текстовый префикс для генерации",
    )
    parser.add_argument(
        "--max-length",
        default=150,
        type=int,
        help="Максимальная длина последовательности токенов (по умолчанию: 150)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    generator = RuGPTTextGenerator(model_name_or_path=args.model)

    print(f"Промпт:\n«{args.prompt}»\n")
    print("Генерация текста...", flush=True)

    generated_text = generator.generate(
        text=args.prompt,
        max_length=args.max_length,
    )

    validation = validate_target_words(
        text=generated_text,
        first_word=TARGET_FIRST_WORD,
        second_word=TARGET_SECOND_WORD,
    )

    col1_width = 20
    col2_width = 14
    col3_width = 16

    print("\n" + "=" * 80)
    print("РЕЗУЛЬТАТ ГЕНЕРАЦИИ:")
    print("-" * 80)
    print(generated_text)
    print("=" * 80 + "\n")

    print(f"{'Параметр':<{col1_width}} | {'Значение':<{col2_width}} | {'Статус':<{col3_width}}")
    print(f"{'-' * col1_width}-+-{'-' * col2_width}-+-{'-' * col3_width}")
    print(f"{'Первое слово':<{col1_width}} | {TARGET_FIRST_WORD:<{col2_width}} | {'Найдено' if validation.has_first else 'Не найдено':<{col3_width}}")
    print(f"{'Второе слово':<{col1_width}} | {TARGET_SECOND_WORD:<{col2_width}} | {'Найдено' if validation.has_second else 'Не найдено':<{col3_width}}")
    print(f"{'Порядок следования':<{col1_width}} | {'1 -> 2':<{col2_width}} | {'Соблюден' if validation.is_ordered else 'Нарушен':<{col3_width}}")
    print("-" * (col1_width + col2_width + col3_width + 6))

    if validation.is_success:
        print(f"\nИТОГ: Оба слова найдены в заданном порядке (позиции: {validation.first_index} < {validation.second_index}).")
    else:
        print("\nИТОГ: Условие не выполнено.")


if __name__ == "__main__":
    main()