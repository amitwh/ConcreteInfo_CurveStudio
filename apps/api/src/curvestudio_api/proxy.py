"""The real client address behind reverse proxies, without trusting what a client can forge.

Each trusted proxy appends the address it received the request from to ``X-Forwarded-For``.
With ``hops`` trusted proxies in front, the client is therefore the ``hops``-th entry counted
from the right; everything left of it is supplied by the client and ignored. A forwarded header
is honoured only when the socket peer is on a trusted network; behind a directly reachable
public peer it is ignored, so a client cannot pick its own rate-limit bucket.
"""

import ipaddress
from collections.abc import Iterable

_Address = ipaddress.IPv4Address | ipaddress.IPv6Address

# Loopback and link-local come from the address properties. The RFC 1918 and RFC 4193 private
# ranges are listed explicitly because ``is_private`` also marks documentation ranges (such as
# 203.0.113.0/24 and 2001:db8::/32), which would trust an arbitrary public peer.
_PRIVATE_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("fc00::/7"),
)


def _parse(text: str) -> _Address | None:
    candidate = text.strip().strip("[]")
    try:
        return ipaddress.ip_address(candidate)
    except ValueError:
        return None


def _address(text: str) -> str | None:
    parsed = _parse(text)
    return str(parsed) if parsed is not None else None


def _trusted_peer(peer: str) -> bool:
    parsed = _parse(peer)
    if parsed is None:
        return True  # a non-IP peer (Starlette's TestClient): keep trusting, as before
    if isinstance(parsed, ipaddress.IPv6Address) and parsed.ipv4_mapped is not None:
        parsed = parsed.ipv4_mapped
    if parsed.is_loopback or parsed.is_link_local:
        return True
    return any(
        parsed in network for network in _PRIVATE_NETWORKS if network.version == parsed.version
    )


def client_address(forwarded_for: Iterable[str], peer: str | None, hops: int) -> str:
    """The client address to rate-limit on.

    ``forwarded_for`` holds the values of every ``X-Forwarded-For`` header, ``peer`` is the
    socket peer. With ``hops == 0`` (no proxy) only the peer counts. Otherwise the ``hops``-th
    address from the right is used; a header that is missing, too short or not an IP address
    falls back to the peer, so a malformed header never lets a client choose its own key. A
    forward header is ignored altogether when the peer is not a trusted-network address (or is
    absent).
    """
    fallback = peer or "unknown"
    if hops <= 0 or peer is None or not _trusted_peer(peer):
        return fallback
    entries = [part for value in forwarded_for for part in value.split(",") if part.strip()]
    if len(entries) < hops:
        return fallback
    return _address(entries[-hops]) or fallback
