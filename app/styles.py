"""Küçük, uygulama genelinde kullanılan görsel iyileştirmeler."""

from __future__ import annotations

import streamlit as st


_CSS = """
<style>
/* Üst boşluk mobilde de sabit Streamlit araç çubuğuna yer bırakır. */
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding-top: 4.5rem; }
.st-key-scan_header h1 { font-size: clamp(1.65rem, 4vw, 2.25rem); letter-spacing: -.04em; }
.st-key-scan_upload [data-testid="stFileUploaderDropzone"] {
  min-height: 7rem;
  border: 1px dashed #9a96d5;
}
.st-key-scan_upload [data-testid="stFileUploaderDropzone"]:has([aria-label="Add files"]) {
  min-height: 0;
}
.st-key-scan_upload [data-testid="stFileUploaderDropzone"]:focus-within {
  outline: 2px solid #4f46e5;
  outline-offset: 2px;
}
.st-key-scan_pages [class*="st-key-scan_card_selected_"] {
  background: #eeedff;
  border-color: #4f46e5;
}
.st-key-scan_pages [data-testid="stText"],
.st-key-scan_workspace [data-testid="stText"] { min-width: 0; font: inherit; }
.st-key-scan_pages [data-testid="stText"] *,
.st-key-scan_workspace [data-testid="stText"] * { overflow-wrap: anywhere; white-space: normal; }
.st-key-scan_preview { background: #f0efeb; }
.st-key-scan_preview img {
  max-height: 43vh;
  object-fit: contain;
  border-radius: .3rem;
}
.st-key-scan_preview [data-testid="stImageCaption"] { color: #374151; }
.st-key-scan_preview_zoom { max-height: 75vh; overflow: auto; background: #f0efeb; }
.st-key-scan_preview_zoom [data-testid="stImage"] { width: 100%; overflow: auto; }
.st-key-scan_preview_zoom [data-testid="stImageContainer"] { min-width: 1100px; }
.st-key-scan_preview_zoom img { width: 100% !important; max-width: none !important; }
.st-key-page_drawer [data-testid="stExpanderDetails"] { max-height: 78vh; overflow-y: auto; }
.st-key-scan_export { min-width: 0; }
.st-key-scan_export [data-testid="stText"] * { white-space: normal; overflow-wrap: anywhere; }
.st-key-scan_layout :focus-visible, .st-key-scan_export :focus-visible, .st-key-add_more :focus-visible {
  outline: 3px solid #4f46e5; outline-offset: 2px;
}
.st-key-scan_pages button, .st-key-scan_workspace button, .st-key-scan_upload button {
  min-height: 44px;
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding-inline: 1rem; padding-bottom: 1.5rem; }
  .st-key-scan_header[data-testid="stHorizontalBlock"] {
    flex-direction: column;
    align-items: flex-start;
  }
  .st-key-scan_upload [data-testid="stFileUploaderDropzone"] { min-height: 6rem; }
  .st-key-scan_preview img { max-height: 62vh; }
  .st-key-scan_layout > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] { flex-direction: column; }
  .st-key-scan_layout > [data-testid="stLayoutWrapper"] > [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
    flex: 0 0 auto; width: 100%; min-width: 100%;
  }
  .st-key-scan_pages [data-testid="stExpanderDetails"] { max-height: 47vh; overflow-y: auto; }
  .st-key-scan_export button { min-height: 44px; }
}
</style>
"""


def inject_styles() -> None:
    """Enjekte edilen tek CSS bloğunu uygula."""
    st.html(_CSS)
