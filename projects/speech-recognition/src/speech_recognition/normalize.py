"""Language-aware transcript normalization for *scoring*. Raw verbatim text is always kept.

Rules (NORMALIZER_VERSION sr-norm-1.0.0), applied in order:
1. Unicode NFC.
2. Remove non-lexical tags: [hes] [noise] [unclear] [laugh] etc. (any `[...]`).
3. Partial words ending with '-' (e.g. `wor-`) are removed.
4. Lowercase (Unicode-aware; Kazakh/Russian Cyrillic preserved: ә ғ қ ң ө ұ ү һ і ё).
5. Punctuation (Unicode category P*) -> space, except intra-word apostrophes (en: don't)
   and hyphens (kk/ru compounds).
6. Numbers are NOT verbalized in v1 (digits kept as-is); document this when comparing systems.
7. Whitespace collapsed.
"""

from __future__ import annotations

import re
import unicodedata

NORMALIZER_VERSION = "sr-norm-1.0.0"
_TAG = re.compile(r"\[[^\]]*\]")
_PARTIAL = re.compile(r"(?<!\S)\w+-(?=\s|$)")


def normalize(text: str, language: str = "en") -> str:
    t = unicodedata.normalize("NFC", text)
    t = _TAG.sub(" ", t)
    t = _PARTIAL.sub(" ", t)
    t = t.lower()
    out = []
    for i, ch in enumerate(t):
        if unicodedata.category(ch).startswith("P"):
            prev_ok = i > 0 and t[i - 1].isalnum()
            next_ok = i + 1 < len(t) and t[i + 1].isalnum()
            if ch in "'’" and prev_ok and next_ok:
                out.append("'")
                continue
            if ch == "-" and prev_ok and next_ok:
                out.append("-")
                continue
            out.append(" ")
        else:
            out.append(ch)
    return " ".join("".join(out).split())


def count_disfluencies(verbatim: str) -> dict[str, int]:
    tags = [m.group(0).lower() for m in _TAG.finditer(verbatim)]
    return {
        "hesitations": sum(t in ("[hes]", "[uh]", "[um]") for t in tags),
        "partial_words": len(_PARTIAL.findall(verbatim)),
    }
