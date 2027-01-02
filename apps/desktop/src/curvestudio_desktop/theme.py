"""ConcreteInfo theme: bundled fonts, brand tokens, palette, QSS and pyqtgraph.

One place owns the look: the brand tokens below feed both the Qt palette and the
generated stylesheet, so native popups (combo lists, menus) and styled widgets agree.
:func:`apply_theme` is idempotent and safe to call again at runtime (View → Theme):
it applies Fusion, swaps the palette and stylesheet, and reconfigures pyqtgraph.

The preferences are stored in QSettings: ``appearance/theme`` (``system``, ``light`` or
``dark``) and ``appearance/fontScale`` (``small``, ``medium`` or ``large``). ``system``
follows the platform colour scheme Qt reports, including changes while the app runs.
"""

from importlib import resources
from typing import Literal

from PySide6.QtCore import QObject, QSettings, Signal
from PySide6.QtGui import QColor, QFont, QFontDatabase, QGuiApplication, QPalette
from PySide6.QtWidgets import QApplication

Scheme = Literal["light", "dark", "unknown"]
Preference = Literal["system", "light", "dark"]
FontScale = Literal["small", "medium", "large"]

THEME_SETTINGS_KEY = "appearance/theme"
DEFAULT_PREFERENCE: Preference = "system"
THEME_CHOICES: tuple[tuple[Preference, str], ...] = (
    ("system", "&System"),
    ("light", "&Light"),
    ("dark", "&Dark"),
)
"""The theme choices in display order, for the View → Theme menu and the Preferences dialog.
The labels carry menu mnemonics; a combo box shows them without the ``&``."""

FONT_SCALE_SETTINGS_KEY = "appearance/fontScale"
DEFAULT_FONT_SCALE: FontScale = "medium"
FONT_SCALE_CHOICES: tuple[tuple[FontScale, str], ...] = (
    ("small", "Small (90%)"),
    ("medium", "Medium (100%)"),
    ("large", "Large (125%)"),
)
"""The UI text-size choices in order; the default (Medium) is the historical 10 pt."""
_FONT_SCALE_FACTORS: dict[FontScale, float] = {
    "small": 0.9,
    "medium": 1.0,
    "large": 1.25,
}

_INTER = "Inter"
_MONO = "JetBrains Mono"
_UI_POINT_SIZE = 10
_FONT_POINT_SIZE = 10
_FONT_FILES = (
    "Inter-Regular.ttf",
    "Inter-Medium.ttf",
    "Inter-SemiBold.ttf",
    "JetBrainsMono-Regular.ttf",
    "JetBrainsMono-Medium.ttf",
)

# pyqtgraph's historical colours: existing callers and tests rely on these values.
_DARK_BACKGROUND = "#1e1e1e"
_DARK_FOREGROUND = "#d4d4d4"

LIGHT_TOKENS: dict[str, str] = {
    "bg": "#fafbfc",
    "surface": "#ffffff",
    "text": "#464646",
    "heading": "#0d0b09",
    "muted": "#6e6c6c",
    "border": "#e3e3e3",
    "accent": "#e5461f",
    "accent_dark": "#c93a18",
    "success": "#1a7a56",
    "warning": "#a86b00",
    "danger": "#b42318",
    "selection": "#fdf3f1",
    "on_accent": "#ffffff",
}

DARK_TOKENS: dict[str, str] = {
    "bg": "#0d0b09",
    "surface": "#1c1917",
    "text": "#f1f1f1",
    "heading": "#ffffff",
    "muted": "#9a9696",
    "border": "#33302e",
    "accent": "#e5461f",
    "accent_dark": "#ff6b47",
    "success": "#4ecb8d",
    "warning": "#e8c56a",
    "danger": "#f2b8b5",
    "selection": "#2a1a15",
    "on_accent": "#ffffff",
}

_SCHEMES: tuple[Preference, ...] = ("system", "light", "dark")
_FONT_SCALES: tuple[FontScale, ...] = ("small", "medium", "large")
_current_scheme: Scheme = "light"
_current_preference: Preference = DEFAULT_PREFERENCE
_current_font_scale: FontScale = DEFAULT_FONT_SCALE
_fonts_loaded = False
_live_scheme_app: QApplication | None = None
_applied_state: tuple[int, Scheme, FontScale] | None = None


class _ThemeSignals(QObject):
    """Theme changes broadcast to the open windows (live system changes included)."""

    schemeChanged = Signal(str)


_theme_signals: _ThemeSignals | None = None


def theme_signals() -> _ThemeSignals:
    """The one notifier a window can connect to for scheme changes."""
    global _theme_signals
    if _theme_signals is None:
        _theme_signals = _ThemeSignals()
    return _theme_signals


# -- fonts -----------------------------------------------------------------------------------


def ensure_fonts_loaded() -> None:
    """Load the bundled Inter and JetBrains Mono faces once (missing files are skipped)."""
    global _fonts_loaded
    if _fonts_loaded:
        return
    _fonts_loaded = True
    base = resources.files("curvestudio_desktop") / "resources" / "fonts"
    for name in _FONT_FILES:
        try:
            with resources.as_file(base / name) as path:
                QFontDatabase.addApplicationFont(str(path))
        except OSError, ModuleNotFoundError:
            continue  # a partial install must never stop the app from starting


def application_font(scale: FontScale | None = None) -> QFont:
    """The UI font: Inter 10 pt at Medium, scaled by the persisted text-size preference."""
    chosen = _current_font_scale if scale is None else _normalise_font_scale(scale)
    font = QFont(_INTER)
    font.setPointSizeF(_UI_POINT_SIZE * _FONT_SCALE_FACTORS[chosen])
    font.setStyleHint(QFont.StyleHint.SansSerif)
    return font


def mono_font(point_size: float | None = None, *, scale: FontScale | None = None) -> QFont:
    """JetBrains Mono for code, equations and numeric cells (scaled with the UI text)."""
    base = _FONT_POINT_SIZE if point_size is None else float(point_size)
    chosen = _current_font_scale if scale is None else _normalise_font_scale(scale)
    font = QFont(_MONO)
    font.setPointSizeF(base * _FONT_SCALE_FACTORS[chosen])
    font.setStyleHint(QFont.StyleHint.Monospace)
    font.setFixedPitch(True)
    return font


# -- tokens and palette ----------------------------------------------------------------------


def tokens(scheme: Scheme) -> dict[str, str]:
    """The brand tokens for a resolved scheme (``unknown`` resolves to the safe light set)."""
    return dict(DARK_TOKENS if scheme == "dark" else LIGHT_TOKENS)


def current_scheme() -> Scheme:
    """The scheme :func:`apply_theme` last applied (light before the first call)."""
    return _current_scheme


def current_tokens() -> dict[str, str]:
    return tokens(_current_scheme)


def color_scheme(app: QGuiApplication) -> Scheme:
    """The system colour scheme as Qt reports it ("unknown" on older platforms)."""
    hints = app.styleHints()
    if hints is None:
        return "unknown"
    from PySide6.QtCore import Qt

    scheme = hints.colorScheme()
    if scheme is Qt.ColorScheme.Dark:
        return "dark"
    if scheme is Qt.ColorScheme.Light:
        return "light"
    return "unknown"


def resolve_scheme(app: QGuiApplication, preference: Preference) -> Scheme:
    """The concrete light/dark scheme a preference resolves to (system fallback: light)."""
    if preference == "dark":
        return "dark"
    if preference == "light":
        return "light"
    reported = color_scheme(app)
    return "light" if reported == "unknown" else reported


def palette_for(scheme: Scheme) -> QPalette:
    """The Fusion palette matching the brand tokens (so native popups agree with the QSS)."""
    palette_tokens = DARK_TOKENS if scheme == "dark" else LIGHT_TOKENS
    palette = QPalette()
    roles = (
        (QPalette.ColorRole.Window, palette_tokens["bg"]),
        (QPalette.ColorRole.WindowText, palette_tokens["text"]),
        (QPalette.ColorRole.Base, palette_tokens["surface"]),
        (QPalette.ColorRole.AlternateBase, palette_tokens["bg"]),
        (QPalette.ColorRole.Text, palette_tokens["text"]),
        (QPalette.ColorRole.Button, palette_tokens["surface"]),
        (QPalette.ColorRole.ButtonText, palette_tokens["text"]),
        (QPalette.ColorRole.BrightText, palette_tokens["heading"]),
        (QPalette.ColorRole.Highlight, palette_tokens["accent"]),
        (QPalette.ColorRole.HighlightedText, palette_tokens["on_accent"]),
        (QPalette.ColorRole.ToolTipBase, palette_tokens["heading"]),
        (QPalette.ColorRole.ToolTipText, palette_tokens["bg"]),
        (QPalette.ColorRole.PlaceholderText, palette_tokens["muted"]),
        (QPalette.ColorRole.Link, palette_tokens["accent"]),
    )
    for role, value in roles:
        palette.setColor(role, QColor(value))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
        QPalette.ColorRole.HighlightedText,
    ):
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(palette_tokens["muted"]))
    palette.setColor(
        QPalette.ColorGroup.Disabled, QPalette.ColorRole.Highlight, QColor(palette_tokens["border"])
    )
    return palette


# -- preference persistence ------------------------------------------------------------------


def _normalise_preference(value: object) -> Preference:
    text = str(value).strip().lower() if value is not None else ""
    return text if text in _SCHEMES else DEFAULT_PREFERENCE


def _normalise_font_scale(value: object) -> FontScale:
    text = str(value).strip().lower() if value is not None else ""
    if text == "small":
        return "small"
    if text == "large":
        return "large"
    return "medium"


def theme_preference(settings: QSettings | None = None) -> Preference:
    """The stored preference (``system`` when unset or invalid)."""
    store = settings if settings is not None else QSettings()
    return _normalise_preference(store.value(THEME_SETTINGS_KEY, DEFAULT_PREFERENCE))


def set_theme_preference(preference: Preference, settings: QSettings | None = None) -> None:
    """Persist the preference; callers that switch interactively also call apply_theme."""
    store = settings if settings is not None else QSettings()
    store.setValue(THEME_SETTINGS_KEY, _normalise_preference(preference))
    store.sync()


def font_scale_preference(settings: QSettings | None = None) -> FontScale:
    """The stored UI text-size preference (``medium`` when unset or invalid)."""
    store = settings if settings is not None else QSettings()
    return _normalise_font_scale(store.value(FONT_SCALE_SETTINGS_KEY, DEFAULT_FONT_SCALE))


def set_font_scale_preference(scale: FontScale, settings: QSettings | None = None) -> None:
    """Persist the text-size preference; interactive switches also call apply_theme."""
    store = settings if settings is not None else QSettings()
    store.setValue(FONT_SCALE_SETTINGS_KEY, _normalise_font_scale(scale))
    store.sync()


# -- application -----------------------------------------------------------------------------


def _wire_live_color_scheme(app: QApplication) -> None:
    """Connect the platform's colour-scheme changes once, so System follows the OS live."""
    global _live_scheme_app
    if _live_scheme_app is app:
        return
    hints = app.styleHints()
    signal = getattr(hints, "colorSchemeChanged", None)
    if signal is None:
        return  # older Qt: the preference is applied on the next apply_theme call
    signal.connect(lambda *_args: _on_color_scheme_changed(app))
    _live_scheme_app = app


def _on_color_scheme_changed(app: QApplication) -> None:
    if _current_preference != "system":
        return
    apply_theme(app, preference="system", font_scale=_current_font_scale)


def apply_theme(
    app: QApplication,
    scheme: Scheme | None = None,
    *,
    preference: Preference | None = None,
    font_scale: FontScale | None = None,
    force: bool = False,
) -> Scheme:
    """Apply Fusion, palette, font and QSS, and point pyqtgraph at the resolved background.

    ``scheme`` keeps the original call shape (adding it also keeps the historical
    pyqtgraph colours). ``preference`` and ``font_scale`` are the persisted choices; when
    either is omitted the stored QSettings value is used. Safe to call again at runtime,
    and connects the platform's colour-scheme change signal once so ``system`` follows OS
    theme changes while the app is open. Idempotent when the same application already has
    the requested scheme and font scale applied.
    """
    global _current_scheme, _current_preference, _current_font_scale, _applied_state
    if preference is None:
        preference = scheme if scheme in ("light", "dark") else theme_preference()
    chosen_scale = font_scale if font_scale is not None else font_scale_preference()
    chosen_scale = _normalise_font_scale(chosen_scale)
    resolved = resolve_scheme(app, preference)

    target_state = (id(app), resolved, chosen_scale)
    if not force and _applied_state == target_state and bool(app.styleSheet()):
        _current_preference = _normalise_preference(preference)
        return resolved

    import pyqtgraph as pg

    from curvestudio_desktop.views.styles import stylesheet

    ensure_fonts_loaded()
    app.setStyle("Fusion")
    app.setFont(application_font(chosen_scale))
    app.setPalette(palette_for(resolved))
    app.setStyleSheet(stylesheet(resolved))
    app.setProperty("curvestudioTheme", resolved)

    _current_scheme = resolved
    _current_preference = _normalise_preference(preference)
    _current_font_scale = chosen_scale
    _applied_state = target_state
    _wire_live_color_scheme(app)
    if resolved == "dark":
        pg.setConfigOptions(background=_DARK_BACKGROUND, foreground=_DARK_FOREGROUND)
    else:  # light, and the safe default when the platform does not say
        pg.setConfigOptions(background="w", foreground="k")
    theme_signals().schemeChanged.emit(resolved)
    return resolved


__all__ = [
    "DARK_TOKENS",
    "DEFAULT_FONT_SCALE",
    "DEFAULT_PREFERENCE",
    "FONT_SCALE_CHOICES",
    "FONT_SCALE_SETTINGS_KEY",
    "LIGHT_TOKENS",
    "THEME_CHOICES",
    "THEME_SETTINGS_KEY",
    "FontScale",
    "Preference",
    "Scheme",
    "application_font",
    "apply_theme",
    "color_scheme",
    "current_scheme",
    "current_tokens",
    "ensure_fonts_loaded",
    "font_scale_preference",
    "mono_font",
    "palette_for",
    "resolve_scheme",
    "set_font_scale_preference",
    "set_theme_preference",
    "theme_preference",
    "theme_signals",
    "tokens",
]
