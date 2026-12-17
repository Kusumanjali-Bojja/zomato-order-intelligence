
"""Output guardrail for sensitive data and unapproved URLs."""

import re
from urllib.parse import urlsplit


# --------------------------------------------------
# APPROVED DOMAINS
# --------------------------------------------------

ALLOWED_DOMAINS = {
    "zomato.com",
    "www.zomato.com"
}


# --------------------------------------------------
# SENSITIVE DATA PATTERNS
# --------------------------------------------------

EMAIL_PATTERN = re.compile(
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"
)

MOBILE_PATTERN = re.compile(
    r"(?<!\d)\d{10}(?!\d)"
)

CARD_PATTERN = re.compile(
    r"(?<!\d)(?:\d[ -]?){15}\d(?!\d)"
)

URL_PATTERN = re.compile(
    r"(?:https?://|www\.)[^\s<>\"']+",
    re.IGNORECASE
)


# --------------------------------------------------
# URL FILTERING
# --------------------------------------------------

def filter_urls(text):

    removed_urls = []

    def replace_url(match):

        original = match.group(0)

        url = original.rstrip(".,;:!?)]}")
        trailing = original[len(url):]

        candidate = (
            "https://" + url
            if url.lower().startswith("www.")
            else url
        )

        try:
            parsed = urlsplit(candidate)
            domain = (parsed.hostname or "").lower()

            allowed = (
                parsed.scheme in {"http", "https"}
                and domain in ALLOWED_DOMAINS
                and parsed.username is None
                and parsed.password is None
            )

        except ValueError:
            allowed = False

        if allowed:
            return original

        removed_urls.append(url)

        return "[LINK_REMOVED]" + trailing

    cleaned = URL_PATTERN.sub(replace_url, text)

    return cleaned, len(removed_urls)


# --------------------------------------------------
# OUTPUT SANITIZATION
# --------------------------------------------------

def sanitize_output(text):

    text = str(text)

    # Filter links before masking other information.
    cleaned, removed_links = filter_urls(text)

    # Mask card-like numbers before mobile numbers.
    cleaned, card_count = CARD_PATTERN.subn(
        "[CARD_REDACTED]",
        cleaned
    )

    cleaned, email_count = EMAIL_PATTERN.subn(
        "[EMAIL_REDACTED]",
        cleaned
    )

    cleaned, mobile_count = MOBILE_PATTERN.subn(
        "[MOBILE_REDACTED]",
        cleaned
    )

    return {
        "answer": cleaned,
        "modified": cleaned != text,
        "emails_masked": email_count,
        "mobiles_masked": mobile_count,
        "cards_masked": card_count,
        "links_removed": removed_links
    }
