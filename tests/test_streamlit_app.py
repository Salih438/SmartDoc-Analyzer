from __future__ import annotations

from base64 import b64decode
from pathlib import Path

import cv2
import numpy as np
import pytest

from app.i18n import t
from src.analysis.image_info import ImageDecodeError, load_image_from_bytes


def _encoded_image(extension: str = ".png") -> bytes:
    image = np.full((180, 220, 3), 245, dtype=np.uint8)
    cv2.rectangle(image, (20, 20), (200, 160), (20, 20, 20), 2)
    cv2.putText(image, "TEST", (55, 100), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 0), 2)
    ok, encoded = cv2.imencode(extension, image)
    assert ok
    return encoded.tobytes()


@pytest.mark.parametrize("extension", [".png", ".jpg"])
def test_load_image_from_supported_bytes(extension: str) -> None:
    decoded = load_image_from_bytes(_encoded_image(extension))
    assert decoded.shape == (180, 220, 3)
    assert decoded.dtype == np.uint8


@pytest.mark.parametrize(("payload", "filename", "reason"), [
    (b"", "bos.png", "empty"),
    (b"not an image", "bozuk.png", "corrupt"),
    (b"\x89PNG\r\n\x1a\ntruncated", "eksik.png", "corrupt"),
    (b64decode("R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7"), "baska.png", "unsupported"),
    (b"unknown data", "belge.gif", "unsupported"),
])
def test_load_image_from_bytes_rejects_empty_unsupported_and_corrupt(
    payload: bytes, filename: str, reason: str,
) -> None:
    with pytest.raises(ImageDecodeError) as error:
        load_image_from_bytes(payload, filename=filename)
    assert error.value.reason == reason


def test_oversized_photo_is_rejected_before_decoding(monkeypatch) -> None:
    from src.analysis import image_info

    encoded = _encoded_image()
    monkeypatch.setattr(image_info, "MAX_SCAN_IMAGE_PIXELS", 180 * 220 - 1)
    monkeypatch.setattr(cv2, "imdecode", lambda *_: pytest.fail("Oversized photo reached OpenCV"))
    with pytest.raises(ImageDecodeError) as error:
        load_image_from_bytes(encoded, filename="large.png")
    assert error.value.reason == "too_many_pixels"


def test_preview_is_scaled_copy_and_keeps_input_unchanged() -> None:
    from app.components.image_viewer import preview_image

    original = np.full((900, 700, 3), 30, dtype=np.uint8)
    saved = original.copy()
    preview = preview_image(original, max_dimension=350)
    assert max(preview.shape[:2]) == 350
    assert np.array_equal(original, saved)


def test_download_stem_keeps_unicode_and_removes_path_separators() -> None:
    from app.main import _safe_download_stem

    assert _safe_download_stem("şube/Çalışma Örneği.png") == "Çalışma Örneği"
    assert _safe_download_stem("../?.jpg") == "_"


def _app_test():
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    app_path = Path(__file__).resolve().parents[1] / "app" / "main.py"
    return streamlit_testing.AppTest.from_file(str(app_path))


def test_streamlit_app_launches_and_uploaded_image_renders_tabs() -> None:
    app = _app_test().run()
    assert not app.exception
    assert not app.tabs
    assert app.segmented_control(key="main_view").value == t("scan")
    app.file_uploader[0].set_value(("örnek.png", _encoded_image(), "image/png"))
    app.run(timeout=20)
    assert not app.exception
    assert app.button(key="prepare_pdf")
    assert not app.get("download_button")


def _prepare(app, extension="pdf"):
    if app.segmented_control(key="output_format").value != extension:
        app.segmented_control(key="output_format").set_value(extension).run(timeout=30)
    app.button(key=f"prepare_{extension}").click().run(timeout=30)
    assert not app.exception
    return app.session_state["prepared_output"]


def _show_advanced(app):
    return app.segmented_control(key="main_view").set_value(t("advanced")).run(timeout=30)


def test_not_found_warns_and_pipeline_does_not_emit_output_without_opt_in() -> None:
    app = _app_test().run()
    uniform = np.full((160, 200, 3), 127, dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", uniform)
    assert ok
    app.file_uploader[0].set_value(("uniform.png", encoded.tobytes(), "image/png"))
    app.run(timeout=20)
    assert not app.exception
    assert any("uniform.png" in item.value and "belge sınırı" in item.value for item in app.warning)
    assert any(button.label == t("approve_page") for button in app.button)
    assert not app.get("download_button")
    next(button for button in app.button if button.label == t("approve_page")).click().run(timeout=30)
    assert not app.exception
    assert _prepare(app).data.startswith(b"%PDF")


def test_pipeline_results_render_in_processing_and_export_tabs_without_duplicate_ids() -> None:
    from src.evaluation.scenes import make_scene

    document = np.full((500, 360, 3), 245, dtype=np.uint8)
    cv2.putText(document, "SMARTDOC", (35, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3, cv2.LINE_AA)
    image, _ = make_scene(document, "frontal_easy", seed=12)
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    app = _app_test().run()
    _show_advanced(app)
    next(widget for widget in app.selectbox if widget.label == "Siyah-beyaz çıktı · Black and white output").select("otsu").run()
    app.file_uploader[0].set_value(("belge.png", encoded.tobytes(), "image/png"))
    app.run(timeout=20)
    assert not app.exception
    downloads = app.get("download_button")
    assert {button.key for button in downloads} >= {
        "processing_result_png",
        "processing_result_json",
        "export_result_png",
        "export_result_json",
    }


def test_comparison_tab_renders_enhancement_section() -> None:
    app = _app_test().run()
    _show_advanced(app)
    app.file_uploader[0].set_value(("örnek.png", _encoded_image(), "image/png"))
    app.run(timeout=20)
    next(button for button in app.button if button.label == "Sonuçları karşılaştır · Compare results").click().run(timeout=30)

    assert not app.exception
    assert any(item.value == "Aydınlatma iyileştirme" for item in app.subheader)


def test_corrupt_upload_is_shown_as_streamlit_error_not_exception() -> None:
    app = _app_test().run()
    app.file_uploader[0].set_value(("bozuk.png", b"broken image", "image/png"))
    app.run(timeout=20)
    assert not app.exception
    assert app.error
    assert "bozuk.png" in app.error[0].value
    assert t("upload_corrupt") in app.error[0].value


def test_ocr_tab_reports_missing_tesseract_without_crashing() -> None:
    from src.ocr.engine import is_available

    app = _app_test().run()
    _show_advanced(app)
    app.file_uploader[0].set_value(("örnek.png", _encoded_image(), "image/png"))
    app.run(timeout=20)
    assert not app.exception
    if not is_available():
        assert any("Metin tanıma kullanılamıyor" in item.value for item in app.info)


def test_scan_tab_pipeline_scan_and_pdf_download_button() -> None:
    from src.evaluation.scenes import make_scene

    document = np.full((500, 360, 3), 245, dtype=np.uint8)
    cv2.putText(document, "SCAN TEST", (30, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3, cv2.LINE_AA)
    image, _ = make_scene(document, "frontal_easy", seed=32)
    success, encoded = cv2.imencode(".png", image)
    assert success

    app = _app_test().run()
    app.file_uploader[0].set_value(("belge.png", encoded.tobytes(), "image/png"))
    app.run(timeout=20)
    assert not app.exception
    if any(button.key.startswith("scan_approve_") for button in app.button):
        next(button for button in app.button if button.key.startswith("scan_approve_")).click().run(timeout=30)
    assert _prepare(app).data.startswith(b"%PDF")
    assert _prepare(app, "png").data.startswith(b"\x89PNG")
    app.segmented_control(key="scan_mode").set_value(t("mode_bw")).run(timeout=30)
    assert not app.exception
    assert not app.get("download_button")
    assert _prepare(app, "png").data.startswith(b"\x89PNG")
    assert app.segmented_control(key="scan_mode").value == t("mode_bw")


def test_scan_uploads_multiple_pages_into_one_a4_pdf() -> None:
    from src.evaluation.scenes import make_scene

    uploads = []
    for seed in (41, 42):
        document = np.full((500, 360, 3), 245, dtype=np.uint8)
        cv2.putText(document, f"PAGE {seed}", (35, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (15, 15, 15), 3, cv2.LINE_AA)
        image, _ = make_scene(document, "frontal_easy", seed=seed)
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        uploads.append((f"page-{seed}.png", encoded.tobytes(), "image/png"))
    uploads.insert(0, ("broken.png", b"not an image", "image/png"))

    app = _app_test().run()
    app.file_uploader[0].set_value(uploads)
    app.run(timeout=60)

    assert not app.exception
    assert any("broken.png" in item.value for item in app.error)
    app.checkbox(key="export_all").check().run(timeout=30)
    result = _prepare(app)
    assert len(result.included) == 2 and len(result.omitted) == 1
    assert "broken.png" in result.omitted[0]
    assert app.get("download_button")[0].proto.url.endswith(".pdf")


def test_scan_auto_mode_change_keeps_result_and_pdf_download() -> None:
    from src.evaluation.scenes import make_scene

    doc = np.full((460, 340, 3), 245, dtype=np.uint8)
    cv2.putText(doc, "AUTO SCAN", (28, 220), cv2.FONT_HERSHEY_SIMPLEX, 1.1, (10, 10, 10), 3, cv2.LINE_AA)
    scene, _ = make_scene(doc, "frontal_easy", seed=52)
    ok, encoded = cv2.imencode(".png", scene)
    assert ok
    app = _app_test().run()
    app.file_uploader[0].set_value(("auto.png", encoded.tobytes(), "image/png"))
    app.run(timeout=30)
    if any(button.key.startswith("scan_approve_") for button in app.button):
        next(button for button in app.button if button.key.startswith("scan_approve_")).click().run(timeout=30)
    before = _prepare(app).data
    app.segmented_control(key="scan_mode").set_value(t("mode_gray")).run(timeout=30)
    assert not app.get("download_button")
    after = _prepare(app).data
    assert before != after
    app.selectbox(key="scan_a4_orientation").set_value("landscape").run(timeout=30)
    assert not app.get("download_button")
    assert after != _prepare(app).data


def test_advanced_controls_are_not_rendered_on_scan_and_reset_to_defaults() -> None:
    app = _app_test().run()
    assert not app.exception
    assert not app.selectbox
    _show_advanced(app)
    assert not app.exception
    assert any(widget.key == "cfg_detect" for widget in app.checkbox)
    detect_denoise = next(widget for widget in app.checkbox if widget.key == "cfg_detect_denoise")
    detect_denoise.check().run()
    assert app.session_state["cfg_detect_denoise"] is True
    next(button for button in app.button if button.key == "cfg_reset").click().run()
    assert not app.exception
    assert app.session_state["cfg_detect_denoise"] is False


def test_natural_filename_sorting_orders_page2_before_page10() -> None:
    from app.main import _natural_sort_key

    assert sorted(["sayfa10.jpg", "sayfa2.jpg"], key=_natural_sort_key) == [
        "sayfa2.jpg", "sayfa10.jpg"
    ]


def test_scan_page_selection_and_reorder_state_follow_natural_order() -> None:
    app = _app_test().run()
    payload = _encoded_image()
    app.file_uploader[0].set_value([
        ("sayfa10.png", payload, "image/png"),
        ("sayfa2.png", payload, "image/png"),
    ])
    app.run(timeout=30)
    assert not app.exception
    assert len(app.session_state["scan_page_order"]) == 2
    before = list(app.session_state["scan_page_order"])
    assert app.session_state["scan_selected_page"] == before[0]
    next(button for button in app.button if button.key.startswith("scan_select_")).click().run(timeout=30)
    assert not app.exception
    assert app.session_state["scan_selected_page"] == before[1]
    next(button for button in app.button if button.key.startswith("scan_up_") and not button.disabled).click().run(timeout=30)
    assert app.session_state["scan_page_order"] == [before[1], before[0]]
    next(button for button in app.button if button.key.startswith("scan_remove_")).click().run(timeout=30)
    assert app.session_state["scan_page_order"] == [before[0]]
    next(button for button in app.button if button.key.startswith("scan_restore_")).click().run(timeout=30)
    assert app.session_state["scan_page_order"] == before
    assert app.session_state["scan_selected_page"] == before[1]


def test_reuploading_removed_file_starts_with_fresh_approval() -> None:
    ok, image = cv2.imencode(".png", np.full((160, 220, 3), 175, dtype=np.uint8))
    assert ok
    upload = ("tam.png", image.tobytes(), "image/png")
    app = _app_test().run()
    app.file_uploader[0].set_value(upload).run(timeout=30)
    next(button for button in app.button if button.key.startswith("scan_approve_")).click().run(timeout=30)
    assert _prepare(app).data.startswith(b"%PDF")
    next(button for button in app.button if button.key.startswith("scan_remove_")).click().run(timeout=30)
    assert not app.get("download_button")
    app.file_uploader[0].set_value([]).run(timeout=30)
    app.file_uploader[0].set_value(upload).run(timeout=30)
    assert not app.exception
    assert any(button.key.startswith("scan_approve_") for button in app.button)
    assert not app.get("download_button")


def test_unapproved_page_in_a_batch_can_be_excluded_while_valid_page_stays_ready() -> None:
    from src.evaluation.scenes import make_scene

    scene, _ = make_scene(np.full((500, 360, 3), 245, dtype=np.uint8), "frontal_easy", seed=51)
    ok, document = cv2.imencode(".png", scene)
    assert ok
    ok, uniform = cv2.imencode(".png", np.full((160, 220, 3), 175, dtype=np.uint8))
    assert ok
    app = _app_test().run()
    app.file_uploader[0].set_value([
        ("01-gecerli.png", document.tobytes(), "image/png"),
        ("02-onay.png", uniform.tobytes(), "image/png"),
    ]).run(timeout=30)
    app.checkbox(key="export_all").check().run(timeout=30)
    partial = _prepare(app)
    assert len(partial.included) == 1 and "02-onay.png" in partial.omitted[0]
    next(button for button in app.button if button.key.startswith("scan_select_")).click().run(timeout=30)
    next(button for button in app.button if button.key.startswith("scan_remove_")).click().run(timeout=30)
    assert not app.get("download_button")
    result = _prepare(app)
    assert result.data.startswith(b"%PDF") and not result.omitted


def test_detection_overlay_only_uses_status_appropriate_edges() -> None:
    from app.main import _detection_overlay
    from src.document.detection import DetectionResult

    image = np.zeros((80, 100, 3), dtype=np.uint8)
    corners = np.array([[10, 10], [80, 10], [80, 60], [10, 60]], dtype=np.float32)
    for status, expected_color in (("ok", (0, 180, 90)), ("low_confidence", (0, 180, 255))):
        detection = DetectionResult(corners, status, 0.5, "test", "test")
        overlay = _detection_overlay(image, detection)
        assert tuple(overlay[10, 30]) == expected_color
    missing = DetectionResult(None, "not_found", 0.0, "test", "test")
    np.testing.assert_array_equal(_detection_overlay(image, missing), image)
