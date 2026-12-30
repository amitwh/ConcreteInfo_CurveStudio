"""Accessibility, text-size preference and theme-token contrast in the desktop views."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QPalette
from PySide6.QtWidgets import QApplication, QDialogButtonBox, QLabel, QToolButton

from curvestudio.tools.stats import ScatterPlot
from curvestudio.tools.stats._display import Line
from curvestudio_desktop.theme import (
    FONT_SCALE_CHOICES,
    FONT_SCALE_SETTINGS_KEY,
    application_font,
    apply_theme,
    current_tokens,
    font_scale_preference,
    mono_font,
    tokens,
)
from curvestudio_desktop.views.help_dialog import browser_css
from curvestudio_desktop.views.preferences_dialog import PreferencesDialog
from curvestudio_desktop.views.stats_plots import draw_stats_plot
from curvestudio_desktop.views.styles import stylesheet


@pytest.fixture()
def clean_appearance(qapp):
    """Apply themes freely in a test, then put the application back as it was."""
    from curvestudio_desktop import theme

    style = qapp.style().objectName()
    palette = qapp.palette()
    sheet = qapp.styleSheet()
    font = qapp.font()
    prior = (theme._current_scheme, theme._current_preference, theme._current_font_scale)
    yield qapp
    qapp.setStyle(style)
    qapp.setPalette(palette)
    qapp.setStyleSheet(sheet)
    qapp.setFont(font)
    theme._current_scheme, theme._current_preference, theme._current_font_scale = prior


def ok_button(dialog: PreferencesDialog):
    button = dialog.buttons.button(QDialogButtonBox.StandardButton.Ok)
    assert button is not None
    return button


# -- accessible names --------------------------------------------------------------------------


def test_dock_title_bar_buttons_announce_their_action_and_state(make_window, qtbot) -> None:
    window = make_window()
    qtbot.addWidget(window)
    bar = window._title_bars["analysis"]
    for button in (bar.collapse_button, bar.float_button, bar.close_button):
        assert button.accessibleName()
        assert button.accessibleDescription()
        assert button.toolTip()
    assert bar.collapse_button.accessibleName() == "Collapse panel"
    assert bar.float_button.accessibleName() == "Float panel"
    assert bar.close_button.accessibleName() == "Close panel"

    window.set_dock_collapsed("analysis", True)
    assert bar.collapse_button.accessibleName() == "Expand panel"
    bar._on_floating_changed(True)
    assert bar.float_button.accessibleName() == "Dock panel"
    bar._on_floating_changed(False)
    assert bar.float_button.accessibleName() == "Float panel"


def test_icon_only_toolbar_and_footer_controls_are_announced(make_window, qtbot) -> None:
    window = make_window()
    qtbot.addWidget(window)
    for action in (
        window.action_new,
        window.action_open,
        window.action_save,
        window.action_import,
        window.action_clipboard,
        window.action_log_x,
        window.action_log_y,
        window.action_reset_view,
        window.action_export_plot,
    ):
        button = window._toolbar.widgetForAction(action)
        assert isinstance(button, QToolButton)
        assert button.accessibleName(), f"{action.text()} has no accessible name"
        assert button.accessibleDescription(), f"{action.text()} has no description"

    for icon_name in ("globe", "linkedin", "github"):
        button = window.findChild(QToolButton, f"footerLink-{icon_name}")
        assert button is not None
        assert button.accessibleName()
        assert button.accessibleDescription()


# -- focus styles ------------------------------------------------------------------------------


def test_stylesheet_has_visible_focus_styles_in_light_and_dark() -> None:
    for scheme in ("light", "dark"):
        qss = stylesheet(scheme)
        assert ":focus" in qss
        assert "outline:" in qss
        assert "QPushButton:focus" in qss
        # buttons, inputs and tables all have a focus rule with the scheme's accent token
        for selector in ("QLineEdit:focus", "QTableView:focus", "QTreeWidget:focus"):
            assert selector in qss
        assert tokens(scheme)["accent"] in qss


# -- text size preference ----------------------------------------------------------------------


def test_font_scale_preference_persists_and_keeps_medium_as_10pt(
    qtbot, settings, clean_appearance
) -> None:
    assert font_scale_preference(settings) == "medium"
    assert application_font("medium").pointSizeF() == pytest.approx(10.0)
    assert mono_font(scale="medium").pointSizeF() == pytest.approx(10.0)

    dialog = PreferencesDialog(settings=settings)
    qtbot.addWidget(dialog)
    combo = dialog.font_scale_combo
    assert [combo.itemData(i) for i in range(combo.count())] == [
        scale for scale, _label in FONT_SCALE_CHOICES
    ]
    assert combo.currentData() == "medium"
    combo.setCurrentIndex(combo.findData("large"))
    ok_button(dialog).click()

    assert settings.value(FONT_SCALE_SETTINGS_KEY) == "large"
    assert font_scale_preference(settings) == "large"

    apply_theme(clean_appearance, preference="light", font_scale="large")
    assert clean_appearance.font().pointSizeF() == pytest.approx(12.5)
    apply_theme(clean_appearance, preference="dark", font_scale="small")
    assert clean_appearance.font().pointSizeF() == pytest.approx(9.0)
    apply_theme(clean_appearance, preference="light", font_scale="medium")
    assert clean_appearance.font().pointSizeF() == pytest.approx(10.0)


def test_window_theme_switch_uses_the_stored_font_scale(
    make_window, qtbot, settings, clean_appearance
) -> None:
    settings.setValue(FONT_SCALE_SETTINGS_KEY, "large")
    settings.sync()
    window = make_window()
    qtbot.addWidget(window)
    window.apply_theme_preference("dark")
    assert clean_appearance.font().pointSizeF() == pytest.approx(12.5)
    assert (
        clean_appearance.palette().color(QPalette.ColorRole.Window).name() == current_tokens()["bg"]
    )


# -- live system theme -------------------------------------------------------------------------


def test_system_preference_follows_platform_colour_scheme_changes(
    clean_appearance, monkeypatch
) -> None:
    import curvestudio_desktop.theme as theme

    monkeypatch.setattr(theme, "color_scheme", lambda _app: "light")
    theme.apply_theme(clean_appearance, preference="system", font_scale="medium")
    assert theme.current_scheme() == "light"

    monkeypatch.setattr(theme, "color_scheme", lambda _app: "dark")
    clean_appearance.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Dark)
    assert theme.current_scheme() == "dark"
    assert (
        clean_appearance.palette().color(QPalette.ColorRole.Window).name() == current_tokens()["bg"]
    )

    # an explicit Light preference is not overridden by a platform change
    theme.apply_theme(clean_appearance, preference="light", font_scale="medium")
    clean_appearance.styleHints().colorSchemeChanged.emit(Qt.ColorScheme.Light)
    assert theme.current_scheme() == "light"


# -- dark-mode contrast from tokens ------------------------------------------------------------


def test_help_browser_css_resolves_the_active_theme_tokens(clean_appearance) -> None:
    apply_theme(clean_appearance, preference="dark", font_scale="medium")
    dark_css = browser_css()
    assert current_tokens()["muted"] in dark_css
    assert "#6e6c6c" not in dark_css  # the light-only caption colour is gone
    apply_theme(clean_appearance, preference="light", font_scale="medium")
    assert current_tokens()["muted"] in browser_css()


def test_stats_plot_reference_line_uses_the_theme_muted_colour(clean_appearance, qtbot) -> None:
    import pyqtgraph as pg

    apply_theme(clean_appearance, preference="dark", font_scale="medium")
    widget = pg.PlotWidget()
    qtbot.addWidget(widget)
    plot = ScatterPlot(
        title="Residuals",
        x_label="x",
        y_label="y",
        x=(1.0, 2.0),
        y=(0.0, 1.0),
        lines=(Line(x0=0.0, y0=0.0, x1=2.0, y1=0.0, label="zero"),),
    )
    items = draw_stats_plot(widget.getPlotItem(), plot)
    lines = [
        item
        for item in items
        if isinstance(item, pg.PlotDataItem) and item.opts.get("symbol") is None
    ]
    assert len(lines) == 1
    assert lines[0].opts["pen"].color().name() == current_tokens()["muted"]


def test_empty_start_labels_use_theme_tokens(make_window, qtbot, clean_appearance) -> None:
    apply_theme(clean_appearance, preference="dark", font_scale="medium")
    window = make_window()
    qtbot.addWidget(window)
    intro = window.empty_state.findChild(QLabel, "emptyStartIntro")
    assert intro is not None and intro.styleSheet() == ""
    recent = window.empty_state.findChild(QLabel, "emptyStartRecentTitle")
    assert recent is not None and recent.styleSheet() == ""
    assert current_tokens()["muted"] in QApplication.instance().styleSheet()
