from __future__ import annotations

import logging
from typing import Any, Callable

from mumbo import prompts, storage, validate
from mumbo.client import EmptyContentError, OpenRouterClient
from mumbo.config import (
    ITEMS_PER_MODEL,
    MAX_DESCRIPTION_WORDS,
    MAX_RETRIES,
    MAX_TOKENS_DESCRIBE,
    MAX_TOKENS_GUESS,
    MAX_TOKENS_ITEMS,
    MAX_TOKENS_JUDGE,
    MAX_TOKENS_VOCAB,
    MODELS,
    MODEL_BY_KEY,
    REASONING_EFFORT,
    TEMP_DESCRIBE,
    TEMP_GUESS,
    TEMP_ITEMS,
    TEMP_JUDGE,
    TEMP_VOCAB,
    VOCAB_SIZE,
)

logger = logging.getLogger(__name__)


class Pipeline:
    def __init__(self, client: OpenRouterClient | None = None) -> None:
        self.client = client or OpenRouterClient()
        storage.ensure_dirs()

    def run_all(self) -> dict[str, Any]:
        self.stage_vocab()
        self.stage_items()
        self.stage_describe()
        self.stage_guess()
        self.stage_judge()
        return self.stage_stats()

    def stage_vocab(self) -> None:
        logger.info("=== stage: vocab ===")
        for model in MODELS:
            existing = storage.load_vocab(model.key)
            if existing and existing.get("words"):
                try:
                    validate.validate_vocab(existing["words"], expected_size=VOCAB_SIZE)
                    logger.info("skip vocab %s (cached)", model.key)
                    continue
                except ValueError:
                    logger.warning("cached vocab %s invalid, regenerating", model.key)

            words = self._generate_with_validation(
                model_id=model.openrouter_id,
                temperature=TEMP_VOCAB,
                base_messages=prompts.vocab_messages(VOCAB_SIZE),
                extract=lambda data: data.get("words"),
                validator=lambda words: validate.validate_vocab(words, expected_size=VOCAB_SIZE),
                max_tokens=MAX_TOKENS_VOCAB,
            )
            storage.save_vocab(
                model.key,
                {
                    "model_key": model.key,
                    "openrouter_id": model.openrouter_id,
                    "display_name": model.display_name,
                    "words": words,
                },
            )
            logger.info("saved vocab %s (%d words)", model.key, len(words))

    def stage_items(self) -> None:
        logger.info("=== stage: items ===")
        for model in MODELS:
            existing = storage.load_items(model.key)
            if existing and existing.get("items"):
                try:
                    validate.validate_items(existing["items"], expected_size=ITEMS_PER_MODEL)
                    logger.info("skip items %s (cached)", model.key)
                    continue
                except ValueError:
                    logger.warning("cached items %s invalid, regenerating", model.key)

            items = self._generate_with_validation(
                model_id=model.openrouter_id,
                temperature=TEMP_ITEMS,
                base_messages=prompts.items_messages(ITEMS_PER_MODEL),
                extract=lambda data: data.get("items"),
                validator=lambda items: validate.validate_items(
                    items, expected_size=ITEMS_PER_MODEL
                ),
                max_tokens=MAX_TOKENS_ITEMS,
            )
            storage.save_items(
                model.key,
                {
                    "model_key": model.key,
                    "openrouter_id": model.openrouter_id,
                    "display_name": model.display_name,
                    "items": items,
                },
            )
            logger.info("saved items %s: %s", model.key, items)

    def stage_describe(self) -> None:
        logger.info("=== stage: describe ===")
        vocabs = {m.key: storage.load_vocab(m.key) for m in MODELS}
        item_lists = {m.key: storage.load_items(m.key) for m in MODELS}
        for m in MODELS:
            if not vocabs[m.key] or not item_lists[m.key]:
                raise SystemExit("Run vocab and items stages first")

        for describer in MODELS:
            vocab = vocabs[describer.key]["words"]
            for list_owner in MODELS:
                items = item_lists[list_owner.key]["items"]
                for idx, item in enumerate(items):
                    existing = storage.load_description(describer.key, list_owner.key, idx)
                    if existing and existing.get("description"):
                        try:
                            validate.validate_description(
                                existing["description"],
                                vocab,
                                max_words=MAX_DESCRIPTION_WORDS,
                            )
                            logger.info(
                                "skip description %s -> %s[%d]",
                                describer.key,
                                list_owner.key,
                                idx,
                            )
                            continue
                        except ValueError:
                            logger.warning(
                                "cached description invalid, regenerating %s/%s/%d",
                                describer.key,
                                list_owner.key,
                                idx,
                            )

                    description = self._generate_with_validation(
                        model_id=describer.openrouter_id,
                        temperature=TEMP_DESCRIBE,
                        base_messages=prompts.describe_messages(
                            item, vocab, max_words=MAX_DESCRIPTION_WORDS
                        ),
                        extract=lambda data: data.get("description"),
                        validator=lambda text, v=vocab: validate.validate_description(
                            text, v, max_words=MAX_DESCRIPTION_WORDS
                        ),
                        max_tokens=MAX_TOKENS_DESCRIBE,
                    )
                    storage.save_description(
                        describer.key,
                        list_owner.key,
                        idx,
                        {
                            "describer": describer.key,
                            "list_owner": list_owner.key,
                            "item_index": idx,
                            "item": item,
                            "description": description,
                        },
                    )
                    logger.info(
                        "saved description %s -> %s[%d]",
                        describer.key,
                        list_owner.key,
                        idx,
                    )

    def stage_guess(self) -> None:
        """Each list owner tries to recover their items from every describer's text."""
        logger.info("=== stage: guess ===")
        item_lists = {m.key: storage.load_items(m.key) for m in MODELS}

        for list_owner in MODELS:
            items = item_lists[list_owner.key]["items"]
            guesser = list_owner  # author of the list guesses
            for describer in MODELS:
                for idx in range(len(items)):
                    desc = storage.load_description(describer.key, list_owner.key, idx)
                    if not desc:
                        raise SystemExit(
                            f"Missing description {describer.key}/{list_owner.key}/{idx}"
                        )

                    existing = storage.load_guess(
                        guesser.key, describer.key, list_owner.key, idx
                    )
                    if existing and existing.get("guess"):
                        logger.info(
                            "skip guess %s on %s/%s[%d]",
                            guesser.key,
                            describer.key,
                            list_owner.key,
                            idx,
                        )
                        continue

                    guess = self._generate_with_validation(
                        model_id=guesser.openrouter_id,
                        temperature=TEMP_GUESS,
                        base_messages=prompts.guess_messages(desc["description"]),
                        extract=lambda data: data.get("guess"),
                        validator=_validate_guess,
                        max_tokens=MAX_TOKENS_GUESS,
                    )
                    storage.save_guess(
                        guesser.key,
                        describer.key,
                        list_owner.key,
                        idx,
                        {
                            "guesser": guesser.key,
                            "describer": describer.key,
                            "list_owner": list_owner.key,
                            "item_index": idx,
                            "item": items[idx],
                            "description": desc["description"],
                            "guess": guess,
                        },
                    )
                    logger.info(
                        "saved guess %s on %s/%s[%d] -> %s",
                        guesser.key,
                        describer.key,
                        list_owner.key,
                        idx,
                        guess,
                    )

    def stage_judge(self) -> None:
        """List owner judges whether the guess matches the intended item."""
        logger.info("=== stage: judge ===")
        for list_owner in MODELS:
            items_payload = storage.load_items(list_owner.key)
            if not items_payload:
                raise SystemExit(f"Missing items for {list_owner.key}")
            items = items_payload["items"]
            for describer in MODELS:
                for idx in range(len(items)):
                    guess_payload = storage.load_guess(
                        list_owner.key, describer.key, list_owner.key, idx
                    )
                    if not guess_payload:
                        raise SystemExit(
                            f"Missing guess {list_owner.key}/{describer.key}/{idx}"
                        )

                    existing = storage.load_judgment(
                        list_owner.key, describer.key, list_owner.key, idx
                    )
                    if existing and "match" in existing:
                        logger.info(
                            "skip judgment %s/%s[%d]",
                            list_owner.key,
                            describer.key,
                            idx,
                        )
                        continue

                    match = self._generate_with_validation(
                        model_id=list_owner.openrouter_id,
                        temperature=TEMP_JUDGE,
                        base_messages=prompts.judge_messages(
                            items[idx], guess_payload["guess"]
                        ),
                        extract=lambda data: data.get("match"),
                        validator=validate.parse_yes_no,
                        max_tokens=MAX_TOKENS_JUDGE,
                    )
                    storage.save_judgment(
                        list_owner.key,
                        describer.key,
                        list_owner.key,
                        idx,
                        {
                            "guesser": list_owner.key,
                            "describer": describer.key,
                            "list_owner": list_owner.key,
                            "item_index": idx,
                            "item": items[idx],
                            "guess": guess_payload["guess"],
                            "match": match,
                            "match_label": "да" if match else "нет",
                        },
                    )
                    logger.info(
                        "saved judgment %s/%s[%d] match=%s",
                        list_owner.key,
                        describer.key,
                        idx,
                        match,
                    )

    def stage_stats(self) -> dict[str, Any]:
        logger.info("=== stage: stats ===")
        per_model: dict[str, Any] = {}
        matrix: list[dict[str, Any]] = []

        for guesser in MODELS:
            by_describer: dict[str, dict[str, Any]] = {}
            for describer in MODELS:
                correct = 0
                total = 0
                details: list[dict[str, Any]] = []
                items_payload = storage.load_items(guesser.key)
                assert items_payload
                for idx in range(len(items_payload["items"])):
                    judgment = storage.load_judgment(
                        guesser.key, describer.key, guesser.key, idx
                    )
                    if not judgment:
                        raise SystemExit(
                            f"Missing judgment {guesser.key}/{describer.key}/{idx}"
                        )
                    total += 1
                    if judgment["match"]:
                        correct += 1
                    details.append(
                        {
                            "item_index": idx,
                            "item": judgment["item"],
                            "guess": judgment["guess"],
                            "match": judgment["match"],
                        }
                    )
                    matrix.append(
                        {
                            "guesser": guesser.key,
                            "describer": describer.key,
                            "list_owner": guesser.key,
                            "item_index": idx,
                            "item": judgment["item"],
                            "guess": judgment["guess"],
                            "match": judgment["match"],
                        }
                    )
                by_describer[describer.key] = {
                    "correct": correct,
                    "total": total,
                    "accuracy": correct / total if total else 0.0,
                    "details": details,
                }

            own = by_describer[guesser.key]
            others = {
                k: v for k, v in by_describer.items() if k != guesser.key
            }
            other_accuracies = [v["accuracy"] for v in others.values()]
            per_model[guesser.key] = {
                "display_name": guesser.display_name,
                "own_description": {
                    "correct": own["correct"],
                    "total": own["total"],
                    "accuracy": own["accuracy"],
                },
                "by_other_describers": {
                    k: {
                        "correct": v["correct"],
                        "total": v["total"],
                        "accuracy": v["accuracy"],
                    }
                    for k, v in others.items()
                },
                "avg_other_describers_accuracy": (
                    sum(other_accuracies) / len(other_accuracies)
                    if other_accuracies
                    else 0.0
                ),
                "by_describer": {
                    k: {
                        "correct": v["correct"],
                        "total": v["total"],
                        "accuracy": v["accuracy"],
                    }
                    for k, v in by_describer.items()
                },
            }

        summary_rows = []
        for key, row in per_model.items():
            summary_rows.append(
                {
                    "model": key,
                    "display_name": row["display_name"],
                    "own_correct": row["own_description"]["correct"],
                    "own_total": row["own_description"]["total"],
                    "own_accuracy": row["own_description"]["accuracy"],
                    "avg_others_accuracy": row["avg_other_describers_accuracy"],
                    **{
                        f"from_{other}": row["by_other_describers"][other]["accuracy"]
                        for other in row["by_other_describers"]
                    },
                }
            )

        payload = {
            "models": [m.key for m in MODELS],
            "design": {
                "vocab_size": VOCAB_SIZE,
                "items_per_model": ITEMS_PER_MODEL,
                "max_description_words": MAX_DESCRIPTION_WORDS,
                "descriptions_total": len(MODELS) * len(MODELS) * ITEMS_PER_MODEL,
                "guesses_total": len(MODELS) * len(MODELS) * ITEMS_PER_MODEL,
                "notes": (
                    "Each model describes every item list using only its own vocab "
                    f"(max {MAX_DESCRIPTION_WORDS} words, exact token match; "
                    ". and , allowed; no other punctuation/digits). "
                    "Each list owner guesses their items from every describer's text. "
                    "The list owner also judges yes/no."
                ),
            },
            "summary": summary_rows,
            "per_model": per_model,
            "matrix": matrix,
        }
        storage.save_stats(payload)
        logger.info("saved stats -> %s", storage.stats_path())
        self._print_summary(summary_rows)
        return payload

    def _print_summary(self, rows: list[dict[str, Any]]) -> None:
        print("\n=== Mumbo-Jumbo results ===")
        for row in rows:
            print(
                f"{row['display_name']}: "
                f"own {row['own_correct']}/{row['own_total']} "
                f"({row['own_accuracy']:.0%}), "
                f"avg others {row['avg_others_accuracy']:.0%}"
            )

    def _generate_with_validation(
        self,
        *,
        model_id: str,
        temperature: float,
        base_messages: list[dict[str, str]],
        extract: Callable[[dict[str, Any]], Any],
        validator: Callable[[Any], Any],
        max_tokens: int,
    ) -> Any:
        messages = [dict(m) for m in base_messages]
        last_error = "unknown"
        tokens = max_tokens
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                data = self.client.chat_json(
                    model=model_id,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=tokens,
                    reasoning_effort=REASONING_EFFORT,
                )
                extracted = extract(data)
                return validator(extracted)
            except EmptyContentError as exc:
                last_error = str(exc)
                tokens = min(tokens * 2, 32768)
                logger.warning(
                    "attempt %d/%d empty content for %s (next max_tokens=%s, effort=%s): %s",
                    attempt,
                    MAX_RETRIES,
                    model_id,
                    tokens,
                    REASONING_EFFORT,
                    last_error,
                )
                messages = [dict(m) for m in base_messages]
                messages[-1] = {
                    "role": "user",
                    "content": base_messages[-1]["content"]
                    + "\n\nВажно: сразу верни только JSON-ответ, без длинных рассуждений.",
                }
            except Exception as exc:  # noqa: BLE001 — collect and retry generation errors
                last_error = str(exc)
                # Nudge temperature on repeated OOV / parse failures to escape loops.
                if "out-of-vocab" in last_error.lower():
                    temperature = min(0.7, max(temperature, 0.2) + 0.1)
                logger.warning(
                    "attempt %d/%d failed for %s (temp=%.2f): %s",
                    attempt,
                    MAX_RETRIES,
                    model_id,
                    temperature,
                    last_error,
                )
                messages = [dict(m) for m in base_messages]
                messages[-1] = {
                    "role": "user",
                    "content": base_messages[-1]["content"]
                    + prompts.repair_suffix(last_error),
                }
        raise RuntimeError(
            f"Failed after {MAX_RETRIES} attempts for {model_id}: {last_error}"
        )


def _validate_guess(value: object) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("guess must be a non-empty string")
    return " ".join(value.split())


def model_keys() -> list[str]:
    return list(MODEL_BY_KEY)
