from __future__ import annotations

import re
from typing import Iterable

WORD_RE = re.compile(r"^[а-яёА-ЯЁ]+$")
# Descriptions may include periods and commas; everything else is forbidden.
HAS_FORBIDDEN_RE = re.compile(r"[^а-яёА-ЯЁ\s.,]")
PUNCT_ONLY_RE = re.compile(r"^[.,]+$")
WORD_WITH_PUNCT_RE = re.compile(r"^([.,]*)([а-яёА-ЯЁ]+)([.,]*)$")


def normalize_word(word: str) -> str:
    return word.strip().lower().replace("ё", "е")


def validate_vocab(words: Iterable[str], *, expected_size: int = 300) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    errors: list[str] = []

    for i, raw in enumerate(words):
        if not isinstance(raw, str):
            errors.append(f"word[{i}] is not a string")
            continue
        token = raw.strip()
        if not token:
            errors.append(f"word[{i}] is empty")
            continue
        if not WORD_RE.fullmatch(token):
            errors.append(f"word[{i}]={token!r} must be Cyrillic letters only")
            continue
        if any(ch.isdigit() for ch in token):
            errors.append(f"word[{i}]={token!r} contains digits")
            continue
        key = normalize_word(token)
        if key in seen:
            errors.append(f"duplicate word after normalize: {token!r}")
            continue
        seen.add(key)
        cleaned.append(key)

    if len(cleaned) != expected_size:
        errors.append(f"expected {expected_size} unique words, got {len(cleaned)}")

    if errors:
        raise ValueError("; ".join(errors[:20]) + (f" … (+{len(errors) - 20})" if len(errors) > 20 else ""))
    return cleaned


def validate_items(items: Iterable[str], *, expected_size: int = 20) -> list[str]:
    cleaned: list[str] = []
    for i, raw in enumerate(items):
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError(f"item[{i}] must be a non-empty string")
        cleaned.append(" ".join(raw.split()))
    if len(cleaned) != expected_size:
        raise ValueError(f"expected {expected_size} items, got {len(cleaned)}")
    if len(set(normalize_word(x) for x in cleaned)) != expected_size:
        raise ValueError("item list contains duplicates")
    return cleaned


def tokenize_description(text: str) -> tuple[list[str], list[str]]:
    """Return (vocab_words, canonical_tokens).

    canonical_tokens keep allowed punctuation (`.` `,`) attached to words;
    vocab_words are normalized Cyrillic lemmas used for the dictionary check
    and the max-words limit.
    """
    if not isinstance(text, str):
        raise ValueError("description must be a string")
    if HAS_FORBIDDEN_RE.search(text):
        bad = sorted(set(HAS_FORBIDDEN_RE.findall(text)))
        raise ValueError(f"description contains forbidden characters: {bad[:20]!r}")
    parts = text.split()
    if not parts:
        raise ValueError("description is empty")

    vocab_words: list[str] = []
    canonical: list[str] = []
    for i, part in enumerate(parts):
        if PUNCT_ONLY_RE.fullmatch(part):
            canonical.append(part)
            continue
        matched = WORD_WITH_PUNCT_RE.fullmatch(part)
        if not matched:
            raise ValueError(
                f"token[{i}]={part!r} must be a Cyrillic word, optionally with . or ,"
            )
        prefix, word, suffix = matched.groups()
        normalized = normalize_word(word)
        vocab_words.append(normalized)
        canonical.append(f"{prefix}{normalized}{suffix}")
    if not vocab_words:
        raise ValueError("description has no words")
    return vocab_words, canonical


def validate_description(
    text: str,
    vocab: list[str] | set[str],
    *,
    max_words: int | None = None,
) -> str:
    vocab_set = {normalize_word(w) for w in vocab}
    words, canonical = tokenize_description(text)
    if max_words is not None and len(words) > max_words:
        raise ValueError(f"description has {len(words)} words, max is {max_words}")
    unknown = sorted({t for t in words if t not in vocab_set})
    if unknown:
        raise ValueError(f"out-of-vocab tokens: {unknown[:30]}")
    # Canonical form: normalized words, preserved ./, single spaces.
    return " ".join(canonical)


def parse_yes_no(value: object) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        v = value.strip().lower().replace("ё", "е")
        if v in {"да", "yes", "true", "1", "y"}:
            return True
        if v in {"нет", "no", "false", "0", "n"}:
            return False
    raise ValueError(f"cannot parse yes/no from {value!r}")
