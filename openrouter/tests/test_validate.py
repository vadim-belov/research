from __future__ import annotations

import unittest

from mumbo.validate import parse_yes_no, validate_description, validate_items, validate_vocab


class ValidateTests(unittest.TestCase):
    def test_vocab_ok(self) -> None:
        words = [f"слово{i}" for i in range(300)]
        # слово0.. — digits not allowed; use letter suffixes
        words = []
        alphabet = "абвгдежзиклмнопрстуфхцчшщыэюя"
        for i in range(300):
            a = alphabet[i % len(alphabet)]
            b = alphabet[(i // len(alphabet)) % len(alphabet)]
            c = alphabet[(i // (len(alphabet) ** 2)) % len(alphabet)]
            words.append(f"{a}{b}{c}к")
        out = validate_vocab(words)
        self.assertEqual(len(out), 300)

    def test_description_allows_comma_and_period(self) -> None:
        vocab = ["огонь", "вода", "небо"]
        self.assertEqual(
            validate_description("огонь, вода. небо", vocab),
            "огонь, вода. небо",
        )

    def test_description_rejects_other_punctuation(self) -> None:
        vocab = ["огонь", "вода", "небо"]
        with self.assertRaises(ValueError):
            validate_description("огонь! вода", vocab)
        with self.assertRaises(ValueError):
            validate_description("огонь — вода", vocab)

    def test_description_exact_match(self) -> None:
        vocab = ["огонь", "вода", "небо"]
        self.assertEqual(validate_description("огонь вода небо", vocab), "огонь вода небо")
        with self.assertRaises(ValueError):
            validate_description("огня вода", vocab)

    def test_description_max_words(self) -> None:
        vocab = ["огонь", "вода"]
        text = " ".join(["огонь", "вода"] * 51)  # 102 words
        with self.assertRaises(ValueError):
            validate_description(text, vocab, max_words=100)
        ok = " ".join(["огонь", "вода"] * 50)  # 100 words
        self.assertEqual(len(validate_description(ok, vocab, max_words=100).split()), 100)

    def test_items(self) -> None:
        base = [
            "смартфон",
            "дрон",
            "роутер",
            "сервер",
            "спутник",
            "ноутбук",
            "планшет",
            "наушники",
            "камера",
            "принтер",
            "сканер",
            "проектор",
            "робот",
            "датчик",
            "чип",
            "аккумулятор",
            "модем",
            "антенна",
            "дисплей",
            "процессор",
        ]
        items = validate_items(base)
        self.assertEqual(len(items), 20)

    def test_yes_no(self) -> None:
        self.assertTrue(parse_yes_no("да"))
        self.assertFalse(parse_yes_no("нет"))


if __name__ == "__main__":
    unittest.main()
