"""Keep the API's secrets out of the processes that read untrusted input.

The upload parser and the job children are forked or spawned from the API process, so they
inherit its whole environment — the JWT signing key, the database URL with its password,
SMTP and OAuth secrets. Nothing in those children needs any of it; scrubbing the variables at
the top of the child means a crafted spreadsheet that somehow achieves code execution cannot
mint a token for any account. This is defence in depth, not a substitute for the parser's own
isolation.
"""

import os

__all__ = ["SECRET_ENV", "scrub_secrets"]

SECRET_ENV: tuple[str, ...] = (
    "CURVESTUDIO_JWT_PRIVATE_KEY_PEM",
    "CURVESTUDIO_JWT_PUBLIC_KEY_PEM",
    "CURVESTUDIO_LICENCE_PUBLIC_KEY_PEM",
    "CURVESTUDIO_DATABASE_URL",
    "CURVESTUDIO_RAZORPAY_KEY_SECRET",
    "CURVESTUDIO_RAZORPAY_WEBHOOK_SECRET",
    "CURVESTUDIO_SMTP_USER",
    "CURVESTUDIO_SMTP_PASSWORD",
    "CURVESTUDIO_OAUTH_GOOGLE_CLIENT_SECRET",
    "CURVESTUDIO_OAUTH_MICROSOFT_CLIENT_SECRET",
    "CURVESTUDIO_OAUTH_LINKEDIN_CLIENT_SECRET",
)
"""Environment variables that must never be visible to a child that parses user files."""


def scrub_secrets() -> list[str]:
    """Remove the secret variables from this process's environment; return their names."""
    removed: list[str] = []
    for name in SECRET_ENV:
        if name in os.environ:
            del os.environ[name]
            removed.append(name)
    return removed
