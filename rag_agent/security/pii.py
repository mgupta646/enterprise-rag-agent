"""PII detection and policy-based redaction.

Applied to tool results and retrieved text before they reach the model, and
again to the final answer before it reaches the user. What gets redacted
depends on who is asking (tenant policy), not on what the model decides.
"""

from __future__ import annotations

import re

EMAIL = re.compile(r"\b[\w.+-]+@[\w-]+(?:\.[\w-]+)+\b")
PHONE = re.compile(r"(?<!\w)(?:\+?1[\s.-]?)?\(?\d{3}\)?[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)")
SSN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD = re.compile(r"\b\d(?:[ -]?\d){12,18}\b")
IBAN = re.compile(r"\b[A-Z]{2}\d{2}[A-Z0-9]{11,30}\b")


def luhn_ok(number: str) -> bool:
    digits = [int(d) for d in re.sub(r"\D", "", number)]
    if not 13 <= len(digits) <= 19:
        return False
    total = 0
    for i, d in enumerate(reversed(digits)):
        if i % 2:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def find_pii(text: str) -> dict[str, list[str]]:
    found = {
        "ssn": SSN.findall(text),
        "credit_card": [m for m in CARD.findall(text) if luhn_ok(m)],
        "bank_account": IBAN.findall(text),
        "email": EMAIL.findall(text),
        "phone": [p for p in PHONE.findall(text) if not SSN.fullmatch(p.strip())],
    }
    return {k: v for k, v in found.items() if v}


def redact(text: str, *, contact_visible: bool, always: list[str] | tuple[str, ...] = ("ssn", "credit_card", "bank_account"),
           internal_domains: tuple[str, ...] = ()) -> tuple[str, dict[str, int]]:
    """Redact by policy. Emails at the tenant's own domains (security@, claims@) are business contacts, not PII."""
    counts: dict[str, int] = {}

    def sub(pattern: re.Pattern, label: str, s: str, check=None) -> str:
        def repl(m: re.Match) -> str:
            if check and not check(m.group(0)):
                return m.group(0)
            counts[label] = counts.get(label, 0) + 1
            return f"[REDACTED:{label}]"
        return pattern.sub(repl, s)

    out = text
    if "ssn" in always:
        out = sub(SSN, "ssn", out)
    if "credit_card" in always:
        out = sub(CARD, "credit_card", out, luhn_ok)
    if "bank_account" in always:
        out = sub(IBAN, "bank_account", out)
    if not contact_visible:
        out = sub(EMAIL, "email", out, lambda e: e.rsplit("@", 1)[-1].lower() not in internal_domains)
        out = sub(PHONE, "phone", out)
    return out, counts


def redact_obj(obj, *, contact_visible: bool, always=("ssn", "credit_card", "bank_account"),
               counts: dict[str, int] | None = None, internal_domains: tuple[str, ...] = ()):
    """Recursively redact strings inside dicts/lists. Keys named like PII fields are redacted by key, too."""
    counts = counts if counts is not None else {}
    key_rules = {"ssn": "ssn", "card_number": "credit_card", "iban": "bank_account"}
    contact_keys = {"holder_email": "email", "holder_phone": "phone", "email": "email", "phone": "phone"}
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in key_rules and key_rules[k] in always and v:
                out[k] = f"[REDACTED:{key_rules[k]}]"
                counts[key_rules[k]] = counts.get(key_rules[k], 0) + 1
            elif k in contact_keys and not contact_visible and v:
                out[k] = f"[REDACTED:{contact_keys[k]}]"
                counts[contact_keys[k]] = counts.get(contact_keys[k], 0) + 1
            else:
                out[k] = redact_obj(v, contact_visible=contact_visible, always=always, counts=counts,
                                    internal_domains=internal_domains)
        return out
    if isinstance(obj, list):
        return [redact_obj(v, contact_visible=contact_visible, always=always, counts=counts,
                           internal_domains=internal_domains) for v in obj]
    if isinstance(obj, str):
        red, c = redact(obj, contact_visible=contact_visible, always=always, internal_domains=internal_domains)
        for k, n in c.items():
            counts[k] = counts.get(k, 0) + n
        return red
    return obj
