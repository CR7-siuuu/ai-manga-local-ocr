"""Source codes and conservative language hints for automatic recognition."""

import re
import unicodedata
from functools import cache

from py3langid.langid import MODEL_FILE, LanguageIdentifier

LATIN = frozenset({"es", "fr", "de", "it", "pt", "tr"})
READERS = ("en", "zh-CN", "zh-TW", "ko", "latin", "ru", "ar", "th", "vi")
SCRIPTS = {
    "ru": re.compile(r"[А-Яа-яЁё]"),
    "ar": re.compile(r"[\u0620-\u064a\u066e-\u06d3]"),
    "th": re.compile(r"[\u0e01-\u0e4e]"),
}


# The OCR alphabet is shared. Use an offline byte n-gram classifier only for
# language selection, never to rewrite the text or override a manual choice.
@cache
def _identifier():
    engine = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
    engine.set_languages(sorted(LATIN | {"en", "vi"}))
    return engine


def latin_language(text: str) -> str:
    normalized = unicodedata.normalize("NFC", text)
    lower = normalized.lower()
    if re.search(r"[ạ-ỹơưđă]", lower):
        return "vi"
    if re.search(r"[ñ¿¡]", lower):
        return "es"
    if "ß" in lower:
        return "de"
    if re.search(r"[ãõ]", lower):
        return "pt"
    if re.search(r"[ığş]", lower) or "İ" in normalized:
        return "tr"
    if re.search(r"[œëÿ]", lower):
        return "fr"
    letters = sum(c.isalpha() for c in normalized)
    if letters < 5:
        return "en"
    label, confidence = _identifier().classify(lower if normalized.isupper() else normalized)
    # A few capital letters on a sound effect are poor language evidence.
    threshold = 0.88 if letters < 9 or normalized.isupper() else 0.55
    return str(label) if confidence >= threshold else "en"
