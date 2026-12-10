from __future__ import annotations

import os
from pathlib import Path

lab4_cache = Path(__file__).resolve().parent.parent / "lab4" / ".cache"
if lab4_cache.exists():
    os.environ["HF_HOME"] = str(lab4_cache)

import argparse
from typing import Final

import numpy as np
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    LogitsProcessor,
    LogitsProcessorList,
)

SEED: Final[int] = 42
DEFAULT_MODEL_NAME: Final[str] = "ai-forever/rugpt3large_based_on_gpt2"
DEFAULT_PROMPT: Final[str] = (
    "Чтобы приготовить вкусный и сытный ужин, возьмите глубокую сковороду, "
    "разогрейте её и аккуратно добавьте туда "
)


class CrazyChefLogitsProcessor(LogitsProcessor):
    """Пользовательский LogitsProcessor: режим 'Безумный повар'."""

    def __init__(
        self,
        tokenizer: AutoTokenizer,
        banned_foods: list[str],
        absurd_groups: dict[str, list[str]],
        boost_value: float = 8.5,
        global_cooldown: int = 5,
        word_cooldown: int = 18,
        min_steps_before_eos: int = 35,
    ) -> None:
        self.tokenizer = tokenizer
        self.boost_value = boost_value
        self.global_cooldown = global_cooldown
        self.word_cooldown = word_cooldown
        self.min_steps_before_eos = min_steps_before_eos

        self.step_count = 0
        self.armed_for_completion = False
        self.completion_depth = 0

        self.banned_single_ids, self.banned_sequences = self._build_ban_rules(banned_foods)
        self.newline_ids = self._find_newline_tokens()

        self.first_token_ids: list[int] = []
        self.token_to_group: dict[int, str] = {}
        self.completion_trie: dict[tuple[int, ...], set[int]] = {}
        self._build_boost_trie(absurd_groups)

    def _build_ban_rules(
        self, words: list[str]
    ) -> tuple[list[int], dict[tuple[int, ...], list[int]]]:
        single_ids: set[int] = set()
        sequences: dict[tuple[int, ...], list[int]] = {}

        for word in words:
            for variant in [word, f" {word}", word.capitalize(), f" {word.capitalize()}"]:
                ids = self.tokenizer.encode(variant, add_special_tokens=False)
                if not ids:
                    continue
                if len(ids) == 1:
                    if len(self.tokenizer.decode([ids[0]]).strip()) >= 3:
                        single_ids.add(ids[0])
                else:
                    prefix = tuple(ids[:-1])
                    sequences.setdefault(prefix, []).append(ids[-1])

        return list(single_ids), sequences

    def _build_boost_trie(self, absurd_groups: dict[str, list[str]]) -> None:
        for group_name, forms in absurd_groups.items():
            for word in forms:
                for variant in [f" {word}", f" {word.capitalize()}"]:
                    ids = self.tokenizer.encode(variant, add_special_tokens=False)
                    if not ids:
                        continue

                    first_str = self.tokenizer.decode([ids[0]]).strip()
                    min_prefix = 3 if len(ids) == 1 else 4
                    if len(first_str) < min_prefix:
                        continue

                    if ids[0] not in self.token_to_group:
                        self.first_token_ids.append(ids[0])
                    self.token_to_group[ids[0]] = group_name

                    for i in range(1, len(ids)):
                        prefix = tuple(ids[:i])
                        self.completion_trie.setdefault(prefix, set()).add(ids[i])

    def _find_newline_tokens(self) -> list[int]:
        nl_ids: set[int] = set()
        for seq in ["\n\n", "\n\n\n"]:
            nl_ids.update(self.tokenizer.encode(seq, add_special_tokens=False))
        return list(nl_ids)

    def reset(self) -> None:
        self.step_count = 0
        self.armed_for_completion = False
        self.completion_depth = 0

    def __call__(
        self, input_ids: torch.LongTensor, scores: torch.FloatTensor
    ) -> torch.FloatTensor:
        self.step_count += 1
        seq = input_ids[0].tolist()

        if self.banned_single_ids:
            scores[:, self.banned_single_ids] = -float("inf")
        for prefix, last_tokens in self.banned_sequences.items():
            p_len = len(prefix)
            if len(seq) >= p_len and tuple(seq[-p_len:]) == prefix:
                scores[:, last_tokens] = -float("inf")

        if self.step_count <= self.min_steps_before_eos:
            if self.tokenizer.eos_token_id is not None:
                scores[:, self.tokenizer.eos_token_id] = -float("inf")
            if self.newline_ids:
                scores[:, self.newline_ids] -= 4.0

        if self.armed_for_completion:
            depth = self.completion_depth + 1
            prefix = tuple(seq[-depth:])
            if prefix in self.completion_trie:
                next_ids = list(self.completion_trie[prefix])
                scores[:, next_ids] += 25.0
                self.completion_depth = depth
                return scores
            self.armed_for_completion = False
            self.completion_depth = 0

        recent_global = seq[-self.global_cooldown :]
        if any(tid in self.token_to_group for tid in recent_global):
            return scores

        recent_tokens = seq[-self.word_cooldown :]
        recent_groups = {
            self.token_to_group[tid]
            for tid in recent_tokens
            if tid in self.token_to_group
        }

        boost_ids = [
            tid for tid in self.first_token_ids
            if self.token_to_group[tid] not in recent_groups
        ]
        if boost_ids:
            scores[:, boost_ids] += self.boost_value
            self.armed_for_completion = True
            self.completion_depth = 0

        return scores


class ControlledTextGenerator:
    """Генератор текста для демонстрации работы LogitsProcessor"""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        print(f"Загрузка модели '{model_name}'...", flush=True)
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForCausalLM.from_pretrained(model_name)
        self.model.eval()

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        print("Модель успешно загружена.\n")

    def generate(
        self,
        prompt: str,
        processors: LogitsProcessorList | None = None,
        max_new_tokens: int = 80,
        seed: int = SEED,
    ) -> str:
        np.random.seed(seed)
        torch.manual_seed(seed)

        inputs = self.tokenizer(prompt, return_tensors="pt")

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.85,
                top_p=0.92,
                top_k=45,
                repetition_penalty=1.4,
                no_repeat_ngram_size=3,
                num_beams=1,
                logits_processor=processors or LogitsProcessorList(),
                pad_token_id=self.tokenizer.eos_token_id,
            )

        return self.tokenizer.decode(
            outputs[0], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Управление генерацией через LogitsProcessor"
    )
    parser.add_argument("--model", default=DEFAULT_MODEL_NAME, type=str)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT, type=str)
    parser.add_argument("--tokens", default=80, type=int)
    parser.add_argument("--seed", default=SEED, type=int)
    parser.add_argument("--boost", default=8.5, type=float)
    return parser.parse_args()


def main() -> None:
    args = parse_arguments()
    engine = ControlledTextGenerator(model_name=args.model)

    banned_foods = [
        "лук", "лука", "луком", "морковь", "моркови", "морковку", "морковкой",
        "картошка", "картошки", "картошку", "картофель", "картофеля", "картофелем",
        "чеснок", "чеснока", "чесноком", "помидоры", "помидоров", "томаты",
        "огурцы", "перец", "перца", "зелень", "зеленью", "укроп", "петрушка",
        "капуста", "капусту", "капусты", "грибы", "грибов", "овощи", "овощей",
        "мясо", "мяса", "мясом", "курица", "курицу", "курицы", "филе",
        "свинина", "свинину", "говядина", "говядину", "фарш", "фарша",
        "колбаса", "колбасу", "колбасы", "сосиски", "сосисок", "рыба", "рыбу", "рыбы",
        "сыр", "сыра", "сыром", "масло", "масла", "маслом", "маслице", "маслица",
        "сливочное", "сливочного", "растительное", "растительного", "оливковое",
        "подсолнечное", "жир", "жира", "сало", "сала", "маргарин",
        "соль", "соли", "вода", "воду", "воды", "водой", "яйца", "яйцо", "яиц",
        "мука", "муку", "муки", "сахар", "сахара", "сметана", "сметаны", "сметану",
        "молоко", "молока", "рис", "риса", "гречка", "гречку", "макароны",
        "специи", "специй", "приправы", "приправа", "бульон", "бульона", "соус", "соуса",
        "майонез", "майонеза", "кетчуп", "хлеб", "хлеба", "лимон", "лимона",
        "гвоздика", "гвоздику", "гвоздики", "гвоздикой",
    ]

    absurd_ingredients = {
        "носки": ["носки", "носков", "носками"],
        "тапки": ["тапки", "тапочки", "тапок"],
        "гвозди": ["гвозди", "гвоздей", "гвоздями"],
        "скрепки": ["скрепки", "скрепок", "скрепками"],
        "болты": ["болты", "болтов", "болтами", "гайки", "гаек"],
        "шурупы": ["шурупы", "шурупов", "шурупами"],
        "мыло": ["мыло", "мыла", "мылом"],
        "кирпич": ["кирпич", "кирпича", "кирпичи", "кирпичей"],
        "пуговицы": ["пуговицы", "пуговиц", "пуговицами"],
        "шнурки": ["шнурки", "шнурков", "шнурками"],
        "монеты": ["монеты", "монет", "монетами"],
        "провода": ["провода", "проводов", "проводами"],
        "батарейки": ["батарейки", "батареек", "батарейками"],
        "ботинки": ["ботинки", "ботинок", "ботинками"],
    }

    processor = CrazyChefLogitsProcessor(
        tokenizer=engine.tokenizer,
        banned_foods=banned_foods,
        absurd_groups=absurd_ingredients,
        boost_value=args.boost,
    )
    custom_processors = LogitsProcessorList([processor])

    print(f"Тестовый промпт:\n«{args.prompt}»")

    print("1. Запуск базовой генерации...", flush=True)
    baseline_output = engine.generate(
        prompt=args.prompt,
        processors=None,
        max_new_tokens=args.tokens,
        seed=args.seed,
    )

    print("2. Запуск С CrazyChefLogitsProcessor...", flush=True)
    processor.reset()
    controlled_output = engine.generate(
        prompt=args.prompt,
        processors=custom_processors,
        max_new_tokens=args.tokens,
        seed=args.seed,
    )

    print("\n" + "=" * 80)
    print("РЕЗУЛЬТАТ ГЕНЕРАЦИЙ")
    print("=" * 80)

    print("\nБАЗОВОЕ ПОВЕДЕНИЕ:")
    print("-" * 80)
    print(baseline_output)

    print("\n" + "-" * 80)
    print("УПРАВЛЯЕМОЕ ПОВЕДЕНИЕ:")
    print("-" * 80)
    print(controlled_output)
    print("=" * 80)


if __name__ == "__main__":
    main()