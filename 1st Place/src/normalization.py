import re

_DASH_RE = re.compile(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]")
_NBSP_RE = re.compile(r"[\u00a0\u2007\u202f]")
_WS_RE = re.compile(r"\s+")


def normalize_clinical_text(text: str) -> str:
    text = _DASH_RE.sub("-", text)
    text = _NBSP_RE.sub(" ", text)
    return _WS_RE.sub(" ", text).strip()
