"""Gloss buffer -> display text. This is NOT ISL translation: it only joins recognised
glosses using a lexicon, and refuses unvalidated entries in strict mode."""
from __future__ import annotations
import json
from dataclasses import dataclass


@dataclass
class LexiconEntry:
    text: str
    validated: bool = False
    validator: str | None = None
    region: str | None = None


class Lexicon:
    def __init__(self, entries: dict):
        self.entries = {k: (v if isinstance(v, LexiconEntry) else LexiconEntry(**v)) for k, v in entries.items()}

    @staticmethod
    def from_json(path):
        with open(path, encoding="utf-8") as f:
            return Lexicon(json.load(f))


class GlossBuffer:
    def __init__(self, lexicon: Lexicon, strict: bool = True, max_len: int = 12):
        self.lex, self.strict, self.max_len = lexicon, strict, max_len
        self.glosses, self.skipped = [], []

    def add(self, gloss: str) -> bool:
        e = self.lex.entries.get(gloss)
        if e is None or (self.strict and not (e.validated and e.validator)):
            self.skipped.append(gloss)
            return False
        self.glosses.append(gloss)
        self.glosses = self.glosses[-self.max_len:]
        return True

    def text(self) -> str:
        parts = []
        for g in self.glosses:
            e = self.lex.entries[g]
            parts.append(e.text if e.validated else f"{e.text}*")
        return " ".join(parts)

    def clear(self):
        self.glosses, self.skipped = [], []
