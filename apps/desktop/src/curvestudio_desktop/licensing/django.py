"""Django helpers for the zero-configuration licensing integration.

Add ``"licensing.django.LicensingMiddleware"`` to ``MIDDLEWARE`` to make the
current licence state available on every request as ``request.licensing``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from . import status as license_status

try:  # Django is optional in non-Django apps that import this module.
    from django.http import JsonResponse
except ImportError:  # pragma: no cover
    JsonResponse = None  # type: ignore[assignment]


class LicensingMiddleware:
    """Attach ``request.licensing`` without blocking unrelated requests."""

    def __init__(self, get_response: Callable[[Any], Any]):
        self.get_response = get_response

    def __call__(self, request: Any) -> Any:
        request.licensing = license_status()
        return self.get_response(request)


def license_status_view(request: Any) -> Any:
    """Read-only JSON endpoint returning the current licence state."""
    current = license_status()
    if JsonResponse is not None:
        return JsonResponse(current)
    return current
