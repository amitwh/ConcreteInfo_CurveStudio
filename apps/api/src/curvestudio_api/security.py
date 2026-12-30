"""Password hashing (Argon2id), RS256 access tokens and opaque refresh tokens."""

import hashlib
import secrets
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt
from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError

from curvestudio_api.errors import ApiError
from curvestudio_api.timeutil import utcnow

ALGORITHM = "RS256"
ACCESS_TYPE = "access"

_hasher = PasswordHasher()  # argon2-cffi defaults: Argon2id with the RFC 9106 low-memory profile
_DUMMY_HASH = _hasher.hash("curvestudio-timing-equaliser")


def hash_password(password: str) -> str:
    return _hasher.hash(password)


def verify_password(stored_hash: str | None, password: str) -> bool:
    """Whether ``password`` matches. With no stored hash a dummy one is checked, so an unknown
    account takes as long as a wrong password."""
    try:
        return _hasher.verify(stored_hash or _DUMMY_HASH, password) and stored_hash is not None
    except VerificationError, InvalidHashError:
        return False


def password_needs_rehash(stored_hash: str) -> bool:
    return _hasher.check_needs_rehash(stored_hash)


def hash_token(token: str) -> str:
    """The SHA-256 hex digest under which a refresh token is stored (never the token itself)."""
    return hashlib.sha256(token.encode()).hexdigest()


def new_refresh_token() -> str:
    return secrets.token_urlsafe(48)


@dataclass(frozen=True)
class JwtKeys:
    private_pem: str
    public_pem: str


def issue_access_token(
    keys: JwtKeys, user_id: uuid.UUID, ttl: timedelta, *, issued_at: datetime | None = None
) -> str:
    now = issued_at or utcnow()
    claims = {
        "sub": str(user_id),
        "typ": ACCESS_TYPE,
        "iat": now,
        "exp": now + ttl,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(claims, keys.private_pem, algorithm=ALGORITHM)


def unauthorized(message: str = "authentication required") -> ApiError:
    return ApiError(401, "UNAUTHORIZED", message, headers={"WWW-Authenticate": "Bearer"})


@dataclass(frozen=True)
class AccessToken:
    """What a verified access token says: the account it belongs to and when it was minted."""

    user_id: uuid.UUID
    issued_at: int


def verify_access_token(keys: JwtKeys, token: str) -> AccessToken:
    """The account and issue time in a valid access token.

    Raises:
        ApiError: 401 for a bad signature, wrong algorithm, expiry, wrong ``typ``, ``sub`` or
        ``iat``.
    """
    try:
        claims = jwt.decode(
            token,
            keys.public_pem,
            algorithms=[ALGORITHM],
            options={"require": ["exp", "iat", "sub", "typ"], "verify_iat": False},
        )
        if claims["typ"] != ACCESS_TYPE:
            raise jwt.InvalidTokenError("not an access token")
        iat = claims["iat"]
        if isinstance(iat, bool) or not isinstance(iat, int | float):
            raise jwt.InvalidTokenError("bad iat")
        return AccessToken(user_id=uuid.UUID(str(claims["sub"])), issued_at=int(iat))
    except (jwt.PyJWTError, ValueError) as exc:
        raise unauthorized("invalid or expired access token") from exc


def issued_before_cutoff(issued_at: int, cutoff: datetime | None) -> bool:
    """Whether a token minted at ``issued_at`` predates ``cutoff``.

    ``iat`` is the JWT's whole-second timestamp, so a token minted in the same second as the
    cutoff counts as before it: only a token with an ``iat`` strictly after the cutoff's
    second is accepted. Naive cutoffs are taken to be UTC, like everything stored.
    """
    if cutoff is None:
        return False
    aware = cutoff if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
    return issued_at <= int(aware.timestamp())


def access_token_issued_at(now: datetime, cutoff: datetime | None) -> datetime:
    """The ``iat`` for a fresh access token, placed after a revocation cutoff.

    A token minted in the same second as the cutoff would read as before it. When the wall
    clock is still in the cutoff's second, the new token is dated at the next second so a
    refresh or immediate re-sign-in is usable at once.
    """
    if cutoff is None:
        return now
    aware = cutoff if cutoff.tzinfo is not None else cutoff.replace(tzinfo=UTC)
    cutoff_s = int(aware.timestamp())
    if int(now.timestamp()) <= cutoff_s:
        return datetime.fromtimestamp(cutoff_s + 1, tz=UTC)
    return now
