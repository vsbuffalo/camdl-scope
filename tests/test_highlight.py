"""Tests for camdl_scope.highlight dual-theme CSS and lexer output."""

from __future__ import annotations

from camdl_scope.highlight import HIGHLIGHT_CSS, highlight_camdl, highlight_toml


def test_highlight_css_supports_light_and_dark_themes_without_light_box() -> None:
    # Must never hardcode Pygments friendly's #f0f0f0 background, which left
    # dark-mode near-white identifiers unreadable on a bright gray panel.
    assert "#f0f0f0" not in HIGHLIGHT_CSS.lower()
    assert "var(--palette-sunken" in HIGHLIGHT_CSS
    assert "var(--palette-ink" in HIGHLIGHT_CSS

    # Dark-mode overrides apply for both OS preference and explicit toggle.
    assert "@media (prefers-color-scheme: dark)" in HIGHLIGHT_CSS
    assert ':root:not([data-theme="light"]) .codehl .n ' in HIGHLIGHT_CSS
    assert ':root[data-theme="dark"] .codehl .n ' in HIGHLIGHT_CSS
    assert ':root[data-theme="dark"] .codehl .p ' in HIGHLIGHT_CSS
    assert ':root[data-theme="dark"] .codehl .k ' in HIGHLIGHT_CSS


def test_highlight_camdl_and_toml_emit_codehl_markup() -> None:
    html = highlight_camdl("let lambda = beta * I / N\n")
    assert 'class="codehl"' in html
    assert '<span class="k">let</span>' in html
    assert '<span class="n">lambda</span>' in html

    toml_html = highlight_toml('[fit]\nalgorithm = "pgas"\n')
    assert 'class="codehl"' in toml_html
