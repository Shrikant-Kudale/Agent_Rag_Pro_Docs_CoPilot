"""Privacy helpers: PII redaction before anything is logged or sent to an external service (GDPR data minimisation)."""
import hashlib, hmac, os, re

_PATTERNS = [
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("IBAN", re.compile(r"\b[A-Z]{2}\d{2}(?:[ ]?[A-Z0-9]{4}){3,7}(?:[ ]?[A-Z0-9]{1,3})?\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("API_KEY", re.compile(r"\b(?:sk|pk|hf|ghp|gho|xox[bp])[-_][A-Za-z0-9_-]{16,}\b")),
    ("IP", re.compile(r"\b(?:\d{1,3}\.){3}\d{1,3}\b")),
    ("PHONE", re.compile(r"(?<![\w])(?:\+|00)\d[\d ()/.-]{7,17}\d\b")),
]


def redact(text):
    """Return (redacted_text, {type: count}). Deterministic, regex-based; it is a safety net, not a guarantee."""
    counts = {}
    for name, rx in _PATTERNS:
        text, n = rx.subn(f"[{name}]", text)
        if n: counts[name] = n
    return text, counts


def pseudonym(text, salt=None):
    """Keyed hash used for audit logs: lets operators correlate repeated queries without storing them."""
    key = (salt or os.environ.get("AUDIT_SALT", "dev-only-change-me")).encode()
    return hmac.new(key, text.encode("utf-8"), hashlib.sha256).hexdigest()[:16]
