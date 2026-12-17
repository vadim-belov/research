from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from mumbo.config import DATA_DIR


def ensure_dirs() -> None:
    for name in (
        "vocabs",
        "items",
        "descriptions",
        "guesses",
        "judgments",
        "meta",
    ):
        (DATA_DIR / name).mkdir(parents=True, exist_ok=True)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def vocab_path(model_key: str) -> Path:
    return DATA_DIR / "vocabs" / f"{model_key}.json"


def items_path(model_key: str) -> Path:
    return DATA_DIR / "items" / f"{model_key}.json"


def description_path(describer: str, list_owner: str, item_index: int) -> Path:
    return DATA_DIR / "descriptions" / f"{describer}__{list_owner}__{item_index}.json"


def guess_path(guesser: str, describer: str, list_owner: str, item_index: int) -> Path:
    return (
        DATA_DIR
        / "guesses"
        / f"{guesser}__{describer}__{list_owner}__{item_index}.json"
    )


def judgment_path(guesser: str, describer: str, list_owner: str, item_index: int) -> Path:
    return (
        DATA_DIR
        / "judgments"
        / f"{guesser}__{describer}__{list_owner}__{item_index}.json"
    )


def stats_path() -> Path:
    return DATA_DIR / "stats.json"


def load_vocab(model_key: str) -> dict[str, Any] | None:
    return _read_json(vocab_path(model_key))


def save_vocab(model_key: str, payload: dict[str, Any]) -> None:
    _write_json(vocab_path(model_key), payload)


def load_items(model_key: str) -> dict[str, Any] | None:
    return _read_json(items_path(model_key))


def save_items(model_key: str, payload: dict[str, Any]) -> None:
    _write_json(items_path(model_key), payload)


def load_description(describer: str, list_owner: str, item_index: int) -> dict[str, Any] | None:
    return _read_json(description_path(describer, list_owner, item_index))


def save_description(
    describer: str, list_owner: str, item_index: int, payload: dict[str, Any]
) -> None:
    _write_json(description_path(describer, list_owner, item_index), payload)


def load_guess(
    guesser: str, describer: str, list_owner: str, item_index: int
) -> dict[str, Any] | None:
    return _read_json(guess_path(guesser, describer, list_owner, item_index))


def save_guess(
    guesser: str, describer: str, list_owner: str, item_index: int, payload: dict[str, Any]
) -> None:
    _write_json(guess_path(guesser, describer, list_owner, item_index), payload)


def load_judgment(
    guesser: str, describer: str, list_owner: str, item_index: int
) -> dict[str, Any] | None:
    return _read_json(judgment_path(guesser, describer, list_owner, item_index))


def save_judgment(
    guesser: str, describer: str, list_owner: str, item_index: int, payload: dict[str, Any]
) -> None:
    _write_json(judgment_path(guesser, describer, list_owner, item_index), payload)


def save_stats(payload: dict[str, Any]) -> None:
    _write_json(stats_path(), payload)


def load_stats() -> dict[str, Any] | None:
    return _read_json(stats_path())
