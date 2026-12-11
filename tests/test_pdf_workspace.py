from pathlib import Path

import cv2
import numpy as np
import pytest

from app.i18n import t
from src.export import pdf_pages
from tests.pdf_samples import sample_pdf
from tests.test_streamlit_app import _app_test, _prepare, _show_advanced


def _photo(width: int, level: int) -> bytes:
    ok, data = cv2.imencode(".png", np.full((160, width, 3), level, np.uint8))
    assert ok
    return data.tobytes()


def _select(app, page_id: str) -> None:
    app.button(key=f"scan_select_{page_id}").click().run(timeout=30)


def test_advanced_analyzes_selected_photo_and_preserves_order_across_views():
    app = _app_test().run()
    app.file_uploader[0].set_value([
        ("a.png", _photo(180, 160), "image/png"),
        ("b.png", _photo(230, 205), "image/png"),
        ("c.png", _photo(290, 215), "image/png"),
    ]).run(timeout=30)
    order = app.session_state["scan_page_order"]
    _select(app, order[2])
    app.button(key=f"scan_up_{order[2]}").click().run(timeout=30)
    _show_advanced(app)
    assert not app.exception
    assert app.selectbox(key="advanced_page").value == order[2]
    assert app.dataframe[0].value.loc[0, "width"] == 290
    app.segmented_control(key="main_view").set_value(t("scan")).run(timeout=30)
    assert app.session_state["scan_page_order"] == [order[0], order[2], order[1]]
    assert app.session_state["scan_selected_page"] == order[2]


def test_pdf_workspace_only_renders_active_preview_and_advanced_uses_same_page(monkeypatch):
    data = sample_pdf(("LAZY A", 280, 420, 0), ("LAZY B", 610, 300, 0), ("LAZY C", 320, 460, 0))
    render = pdf_pages.render_pdf_page
    rendered = []

    def track(pdf, index, **options):
        rendered.append(index)
        return render(pdf, index, **options)

    monkeypatch.setattr(pdf_pages, "render_pdf_page", track)
    app = _app_test().run()
    app.file_uploader[0].set_value(("pages.pdf", data, "application/pdf")).run(timeout=30)
    assert not app.exception
    assert rendered == [0]
    order = app.session_state["scan_page_order"]
    assert len(order) == 3
    assert not app.get("download_button")
    assert _prepare(app).data.startswith(b"%PDF")

    _select(app, order[1])
    assert rendered == [0, 1]
    _show_advanced(app)
    assert not app.exception
    assert app.selectbox(key="advanced_page").value == order[1]
    assert any(item.value == t("advanced_pdf_detection") for item in app.info)
    assert app.dataframe[0].value.loc[0, "width"] == pdf_pages.PDF_PREVIEW_EDGE
    assert rendered == [0, 1]


def test_raster_export_follows_preview_until_pages_are_explicitly_selected():
    data = sample_pdf(("EXPORT A", 300, 460, 0), ("EXPORT B", 280, 420, 0), ("EXPORT C", 420, 280, 0))
    app = _app_test().run()
    app.file_uploader[0].set_value(("exports.pdf", data, "application/pdf")).run(timeout=30)
    order = app.session_state["scan_page_order"]

    assert app.text[-1].value == "exports.pdf · Sayfa 1"
    _select(app, order[1])
    assert app.text[-1].value == "exports.pdf · Sayfa 2"

    app.pills(key="scan_raster_pages").set_value([order[2], order[0]]).run(timeout=30)
    _select(app, order[2])
    assert app.text[-1].value == "exports.pdf · Sayfa 1 → exports.pdf · Sayfa 3"
    assert _prepare(app, "jpg").included == [order[0], order[2]]
    download = next(button for button in app.get("download_button") if button.key == "scan_download")
    assert download.proto.url.endswith(".zip")

    app.pills(key="scan_raster_pages").set_value([]).run(timeout=30)
    assert not app.exception
    assert app.text[-1].value == "exports.pdf · Sayfa 3"


def test_export_summary_counts_only_readable_pages():
    app = _app_test().run()
    app.file_uploader[0].set_value([
        ("valid.pdf", sample_pdf(("VALID", 300, 400, 0)), "application/pdf"),
        ("broken.png", b"bad", "image/png"),
    ]).run()
    app.checkbox(key="export_all").set_value(True).run()

    assert any(t("scan_output_count", format="PDF", count=1) == item.value for item in app.caption)
    assert any("2 sayfa seçildi · 1 okunamayan sayfa" in item.value for item in app.caption)
    output = _prepare(app)
    assert len(output.included) == 1 and "broken.png" in output.omitted[0]
    assert pdf_pages.count_pdf_pages(output.data) == 1


def test_workspace_distinguishes_duplicate_names_and_reports_invalid_pdf_and_overflow():
    data = sample_pdf(*[(f"LIMIT {i}", 300, 450, 0) for i in range(1, 12)])
    locked = (Path(__file__).with_name("fixtures") / "locked.pdf").read_bytes()
    app = _app_test().run()
    app.file_uploader[0].set_value([
        ("a.png", _photo(180, 255), "image/png"),
        ("a.png", _photo(220, 155), "image/png"),
        ("b.pdf", data, "application/pdf"),
        ("c.pdf", locked, "application/pdf"),
        ("d.pdf", b"broken PDF", "application/pdf"),
    ]).run(timeout=30)

    assert not app.exception
    assert len(app.session_state["scan_page_order"]) == 8
    assert any(item.value == t("workspace_file_count", count=5) for item in app.caption)
    names = [item.value for item in app.text]
    assert any("a.png (1)" in name for name in names)
    assert any("a.png (2)" in name for name in names)
    assert any("b.pdf · Sayfa 7–11" in item.value for item in app.warning)
    assert any("c.pdf" in item.value and t("pdf_password") in item.value for item in app.error)
    assert any("d.pdf" in item.value and t("pdf_corrupt") in item.value for item in app.error)
