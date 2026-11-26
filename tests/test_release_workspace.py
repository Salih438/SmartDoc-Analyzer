from dataclasses import replace

import cv2
import numpy as np

from app import output
from app.i18n import t
from app.workspace import PhotoAdjustment
from src import scan
from src.evaluation.scenes import make_scene
from tests.pdf_samples import sample_pdf
from tests.test_streamlit_app import _app_test, _prepare, _show_advanced


def photo_upload(name, seed):
    document = np.full((470, 335, 3), 243, np.uint8)
    cv2.putText(document, name, (20, 190), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (9, 24, 80), 3)
    image, _ = make_scene(document, "frontal_easy", seed=seed)
    return (name, cv2.imencode(".png", image)[1].tobytes(), "image/png")


def test_only_requested_scan_is_rendered_and_exports_require_preparation(monkeypatch):
    scans, pdfs, zips = [], [], []
    original_scan, original_pdf, original_zip = scan.make_scan, output.images_to_pdf, output.ZipFile

    def render(image, mode, **options):
        scans.append(mode)
        return original_scan(image, mode, **options)

    def pdf(images, *args, **kwargs):
        pdfs.append(len(images))
        return original_pdf(images, *args, **kwargs)

    def archive(*args, **kwargs):
        zips.append(True)
        return original_zip(*args, **kwargs)

    monkeypatch.setattr(scan, "make_scan", render)
    monkeypatch.setattr(output, "images_to_pdf", pdf)
    monkeypatch.setattr(output, "ZipFile", archive)
    app = _app_test().run()
    app.file_uploader[0].set_value([photo_upload(f"test-{seed}.png", seed) for seed in (71, 72, 73)]).run()
    assert scans == ["color"] and not pdfs and not zips
    app.checkbox(key="export_all").check().run()
    assert len(_prepare(app).included) == 3 and pdfs == [3]
    assert scans == ["color"] * 3
    app.segmented_control(key="scan_mode").set_value(t("mode_gray")).run()
    assert scans == ["color"] * 3 + ["gray"]
    assert not app.get("download_button")
    assert len(_prepare(app).included) == 3 and pdfs == [3, 3]
    assert len(scans) == 4
    app.segmented_control(key="output_format").set_value("jpg").run()
    assert not zips and not app.get("download_button")
    assert _prepare(app, "jpg").mime == "application/zip" and len(zips) == 1
    assert len(scans) == 4


def test_batch_preserves_geometry_and_original_and_undo_restore_pixels():
    app = _app_test().run()
    uploads = [photo_upload("alpha.png", 76), photo_upload("beta.png", 77)]
    app.file_uploader[0].set_value(uploads).run()
    first, second = app.session_state["scan_page_order"]
    app.button(key=f"scan_rotate_{first}").click().run()
    corners = ((50, 30), (550, 45), (560, 440), (60, 455))
    adjusted = PhotoAdjustment(corners, turns=1)
    app.session_state["scan_adjustments"][second] = adjusted
    app.pills(key="batch_pages").set_value([second, first]).run()
    app.segmented_control(key="batch_mode").set_value("gray").run()
    app.button(key="apply_batch").click().run()
    values = app.session_state["scan_adjustments"]
    assert values[first] == PhotoAdjustment(turns=1, mode="gray")
    assert values[second] == replace(adjusted, mode="gray")
    app.checkbox(key="edit_shadow").uncheck().run()
    app.slider(key="edit_contrast").set_value(145).run()
    edited = _prepare(app, "png").data
    app.button(key="restore_original").click().run()
    original = _prepare(app, "png").data
    decode = lambda data: cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    np.testing.assert_array_equal(decode(original), decode(uploads[0][1]))
    app.button(key="undo_edit").click().run()
    assert _prepare(app, "png").data == edited
    assert app.session_state["scan_adjustments"][second] == replace(adjusted, mode="gray")
    _show_advanced(app)
    app.radio(key="analysis_source").set_value("Tarama sonucu").run()
    assert app.dataframe[0].value.loc[0, "channels"] == 1
    app.segmented_control(key="main_view").set_value(t("scan")).run()
    assert app.segmented_control(key="output_format").value == "png"
    assert not app.exception


def test_removing_last_explicit_export_target_names_new_preview_and_restores_at_capacity():
    data = sample_pdf(*[(f"release {i}", 300, 440, 0) for i in range(9)])
    app = _app_test().run()
    app.file_uploader[0].set_value(("capacity.pdf", data, "application/pdf")).run()
    order = app.session_state["scan_page_order"]
    second = order[1]
    app.pills(key="scan_raster_pages").set_value([second]).run()
    assert _prepare(app).included == [second]
    app.button(key=f"scan_select_{second}").click().run()
    app.button(key=f"scan_remove_{second}").click().run()
    assert len(app.session_state["scan_page_order"]) == 8
    assert not app.get("download_button")
    assert any("Yeni indirme hedefi" in msg.value and "Sayfa 1" in msg.value for msg in app.info)
    assert _prepare(app).included == [order[0]]
    app.button(key=f"scan_restore_{second}").click().run()
    assert app.session_state["scan_selected_page"] == second
    assert app.session_state["scan_page_order"][-1] == second
    assert len(app.session_state["scan_page_order"]) == 8
    assert any("Sayfa 9" in msg.value for msg in app.warning)


def test_unapproved_photo_converts_with_explicit_source_note_but_needs_approval_for_pdf():
    image = np.full((170, 240, 3), 172, np.uint8)
    data = cv2.imencode(".png", image)[1].tobytes()
    app = _app_test().run()
    app.file_uploader[0].set_value(("zemin.png", data, "image/png")).run()
    assert _prepare(app).data is None
    result = _prepare(app, "jpg")
    converted = cv2.imdecode(np.frombuffer(result.data, np.uint8), cv2.IMREAD_COLOR)
    np.testing.assert_array_equal(converted, image)
    assert result.notes and "zemin.png" in result.notes[0]
