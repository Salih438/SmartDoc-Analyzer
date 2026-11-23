"""Küçük, uygulama genelinde kullanılan görsel iyileştirmeler."""

from __future__ import annotations

import streamlit as st


_CSS = """
<style>
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding-top: 2.5rem; }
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
.st-key-scan_pages button, .st-key-scan_workspace button, .st-key-scan_upload button {
  min-height: 44px;
}
@media (max-width: 640px) {
  [data-testid="stMainBlockContainer"] { padding: 2.5rem 1rem 1.5rem; }
  .st-key-scan_upload [data-testid="stFileUploaderDropzone"] { min-height: 6rem; }
  .st-key-scan_preview img { max-height: 62vh; }
}
</style>
"""


def inject_styles() -> None:
    """Enjekte edilen tek CSS bloğunu uygula."""
    st.html(_CSS)
